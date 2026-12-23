"""T5, partie A : protocole d'évaluation rigoureux des modèles finaux (5 variantes × 5 graines).

1. Variabilité : moyenne ± écart-type sur 5 graines ; validation croisée groupée par saison (étape t5_cv).
2. Incertitude : IC à 95 % par bootstrap stratifié sur les échantillons de test.
3. Tests : fusion retenue (GMU) contre le meilleur unimodal et la meilleure fusion simple (choisis sur la
   validation croisée, pas sur le test) : bootstrap apparié, McNemar exact (prédictions appariées, par graine et
   pour l'ensemble des graines), Wilcoxon (scores appariés par pli × graine, et par graine sur le test).
4. Métriques complémentaires : par classe, matrices de confusion, courbes ROC / PR, calibration (ECE, diagramme
   de fiabilité), avant / après mise à l'échelle de température (ajustée sur la validation).
5. Analyse d'erreurs : erreurs de la fusion par sous-groupe (mois, région, nuages, proximité de la frontière
   du label, désaccord entre modèles unimodaux) et liste commentée des erreurs.

Sorties : reports/t5/eval/ (predictions.csv, metrics.json, protocol.md, error_analysis.md, figures).

Usage :
    python -m src.t5.evaluate --config configs/params.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from src.common import get_logger, load_config
from src.t5.common import (
    VARIANTS,
    auprc,
    batches,
    bootstrap_ci,
    ece,
    final_path,
    fit_temperature,
    fmt_ms,
    full_metrics,
    load_model,
    mcnemar,
    out_dir,
    paired_bootstrap_diff,
    reliability,
    run_model,
    stratified_indices,
    wilcoxon,
    write_json,
)

log = get_logger("t5.evaluate")
NAMES = {"image_only": "Image seule", "meteo_only": "Météo seule", "late": "Fusion tardive",
         "concat": "Concaténation", "gmu": "GMU (retenue)"}


def collect_predictions(cfg: dict) -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        mods = cfg["model"]["variants"][v]["modalities"]
        data = {sp: batches(cfg, sp, mods) for sp in ("val", "test")}
        for s in cfg["t5"]["seeds"]:
            model, ck = load_model(final_path(cfg, v, s))
            for sp, (ds, bs) in data.items():
                o = run_model(model, bs)
                rows.append(pd.DataFrame({"variant": v, "seed": s, "split": sp, "sample_id": ds.items.sample_id,
                                          "y": ds.items.label, "p": o["p"], "logit": o["logit"],
                                          "gate": o["gate"] if o["gate"] is not None else np.nan,
                                          "threshold": ck["threshold"]}))
    return pd.concat(rows, ignore_index=True)


def load_cv(cfg: dict) -> pd.DataFrame:
    files = sorted((Path(cfg["t5"]["out_dir"]) / "cv").glob("*.json"))
    return pd.DataFrame([r for f in files for r in json.loads(f.read_text())]) if files else pd.DataFrame()


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    E = cfg["t5"]["eval"]
    out = out_dir(cfg, "eval")
    pred = collect_predictions(cfg)
    pred.to_csv(out / "predictions.csv", index=False)
    seeds = cfg["t5"]["seeds"]

    # --------------------------------------------------------------- métriques par graine
    per_seed, temps = [], {}
    for (v, s), g in pred.groupby(["variant", "seed"], sort=False):
        va, te = g[g.split == "val"], g[g.split == "test"]
        thr = float(te.threshold.iloc[0])
        t = fit_temperature(va.logit.to_numpy(), va.y.to_numpy())
        temps[(v, s)] = t
        m = full_metrics(te.y.to_numpy(), te.p.to_numpy(), thr, E["ece_bins"])
        p_cal = 1 / (1 + np.exp(-te.logit.to_numpy() / t))
        per_seed.append({"variant": v, "seed": s, **{f"test_{k}": x for k, x in m.items()},
                         "val_auprc": auprc(va.y.to_numpy(), va.p.to_numpy()), "temperature": t,
                         "test_ece_calibre": ece(te.y.to_numpy(), p_cal, E["ece_bins"])})
    ps = pd.DataFrame(per_seed)
    ps.to_csv(out / "per_seed.csv", index=False)

    test = pred[pred.split == "test"]
    y = test[(test.variant == VARIANTS[0]) & (test.seed == seeds[0])].y.to_numpy()
    probs = {v: [test[(test.variant == v) & (test.seed == s)].p.to_numpy() for s in seeds] for v in VARIANTS}
    idx = stratified_indices(y, E["bootstrap"], seed=cfg["seed"])

    # --------------------------------------------------------------- validation croisée par saison
    cv = load_cv(cfg)
    cv_summary = {}
    if not cv.empty:
        cv_summary = {v: {"mean": float(g.fold_auprc.mean()), "std": float(g.fold_auprc.std()),
                          "by_fold": g.groupby("fold").fold_auprc.mean().round(4).to_dict()}
                      for v, g in cv.groupby("variant")}

    def pick(cands):                                              # choix sur la validation croisée (sinon validation)
        if cv_summary:
            return max(cands, key=lambda v: cv_summary.get(v, {}).get("mean", -1))
        return max(cands, key=lambda v: ps[ps.variant == v].val_auprc.mean())
    best_uni, best_simple, fusion = pick(["image_only", "meteo_only"]), pick(["late", "concat"]), "gmu"

    # --------------------------------------------------------------- agrégats + IC
    summary = {}
    for v in VARIANTS:
        d = ps[ps.variant == v]
        summary[v] = {c[5:]: {"mean": float(d[c].mean()), "std": float(d[c].std())}
                      for c in d.columns if c.startswith("test_")}
        summary[v]["val_auprc"] = {"mean": float(d.val_auprc.mean()), "std": float(d.val_auprc.std())}
        summary[v]["ci95_auprc"] = bootstrap_ci(y, probs[v], idx, E["alpha"])
        summary[v]["ci95_roc_auc"] = bootstrap_ci(y, probs[v], idx, E["alpha"], metric=roc_auc_score)
        summary[v]["cv_auprc"] = cv_summary.get(v)

    # --------------------------------------------------------------- tests statistiques
    tests = {}
    for other in dict.fromkeys([best_uni, best_simple] + [v for v in VARIANTS if v != fusion]):
        mc_seed = []
        for s in seeds:
            a = test[(test.variant == fusion) & (test.seed == s)]
            b = test[(test.variant == other) & (test.seed == s)]
            mc_seed.append(mcnemar(y, (a.p >= a.threshold).to_numpy().astype(int),
                                   (b.p >= b.threshold).to_numpy().astype(int)))
        ens = {}
        for v in (fusion, other):
            d = test[test.variant == v]
            pm = d.groupby("sample_id", sort=False).p.mean().to_numpy()
            ens[v] = (pm >= d.groupby("seed").threshold.first().mean()).astype(int)
        t = {"bootstrap_apparie": paired_bootstrap_diff(y, probs[fusion], probs[other], idx, E["alpha"]),
             "mcnemar_par_graine": mc_seed, "mcnemar_ensemble": mcnemar(y, ens[fusion], ens[other]),
             "wilcoxon_test_graines": wilcoxon(ps[ps.variant == fusion].test_auprc.tolist(),
                                               ps[ps.variant == other].test_auprc.tolist())}
        if not cv.empty:
            a = cv[cv.variant == fusion].sort_values(["fold", "seed"]).fold_auprc.tolist()
            b = cv[cv.variant == other].sort_values(["fold", "seed"]).fold_auprc.tolist()
            t["wilcoxon_cv_plis_graines"] = wilcoxon(a, b)
        tests[other] = t

    metrics = {"n_test": int(len(y)), "n_stress_test": int(y.sum()), "prevalence": float(y.mean()),
               "seeds": seeds, "fusion": fusion, "best_unimodal": best_uni, "best_simple_fusion": best_simple,
               "variants": summary, "tests": tests, "cv": cv_summary}
    write_json(out / "metrics.json", metrics)

    # --------------------------------------------------------------- figures
    _figures(pred, cv, y, probs, out, E["ece_bins"], temps)
    # --------------------------------------------------------------- analyse d'erreurs
    err_md = error_analysis(cfg, pred, out, fusion, best_uni)
    _write_md(cfg, metrics, ps, out, err_md)
    log.info("Protocole T5 : %s", out / "protocol.md")


# ----------------------------------------------------------------------------- analyse d'erreurs
def error_analysis(cfg: dict, pred: pd.DataFrame, out: Path, fusion: str, best_uni: str) -> str:
    items = pd.read_csv(Path(cfg["paths"]["splits_dir"]) / "test.csv")
    items["region"] = items.site_id.str.split("_").str[0]
    items["month"] = pd.to_datetime(items.date).dt.month
    rain_thr = cfg["alignment"]["label"]["rain_threshold_mm"]
    te = pred[pred.split == "test"]

    def ens(v):
        d = te[te.variant == v]
        g = d.groupby("sample_id", sort=False)
        return g.p.mean(), float(d.groupby("seed").threshold.first().mean()), g.gate.mean()
    p_f, thr_f, gate = ens(fusion)
    p_i, thr_i, _ = ens("image_only")
    p_m, thr_m, _ = ens("meteo_only")
    df = items.set_index("sample_id")
    df["p_fusion"], df["gate_image"] = p_f, gate
    df["p_image"], df["p_meteo"] = p_i, p_m
    df["pred"] = (df.p_fusion >= thr_f).astype(int)
    df["pred_image"], df["pred_meteo"] = (df.p_image >= thr_i).astype(int), (df.p_meteo >= thr_m).astype(int)
    df["erreur"] = np.select([(df.pred == 1) & (df.label == 0), (df.pred == 0) & (df.label == 1)],
                             ["faux positif", "faux négatif"], "correct")
    df["marge_ndmi"] = df.ndmi_mean - df.ndmi_threshold
    df["marge_pluie_mm"] = df.rain_window_mm - rain_thr
    df["proche_frontiere"] = (df.marge_ndmi.abs() < 0.03) | (df.marge_pluie_mm.abs() < 10)
    df["nuageux"] = df.valid_frac < 0.9
    df["desaccord_unimodaux"] = df.pred_image != df.pred_meteo
    df.reset_index().to_csv(out / "error_analysis.csv", index=False)

    def rate(col):
        g = df.groupby(col)
        wrong = (df.erreur != "correct").groupby(df[col])
        return pd.DataFrame({"n": g.size(), "n_stress": g.label.sum(), "erreurs": wrong.sum(),
                             "taux_erreur_%": (100 * wrong.mean()).round(1)})
    lines = [f"Modèle analysé : **{fusion}** (ensemble des {len(cfg['t5']['seeds'])} graines, probabilité moyenne, "
             f"seuil moyen {thr_f:.3f}) sur le test 2024-25. Comparaison : image seule, météo seule.\n",
             f"Erreurs : {(df.erreur == 'faux négatif').sum()} faux négatifs (stress manqués) sur {int(df.label.sum())} "
             f"stress, {(df.erreur == 'faux positif').sum()} faux positifs sur {int((df.label == 0).sum())} non-stress.\n"]
    groups = [("month", "Par mois"), ("region", "Par région"), ("nuageux", "Patch nuageux (< 90 % clair)"),
              ("proche_frontiere", "Proche de la frontière du label (|marge NDMI| < 0,03 ou |marge pluie| < 10 mm)"),
              ("desaccord_unimodaux", "Désaccord entre image seule et météo seule")]
    for col, title in groups:
        lines += [f"\n**{title}**\n", rate(col).to_markdown()]
    err = df[df.erreur != "correct"].sort_values(["erreur", "p_fusion"])
    cols = ["erreur", "site_id", "date", "label", "p_fusion", "p_image", "p_meteo", "gate_image", "marge_ndmi",
            "marge_pluie_mm", "valid_frac"]
    lines += ["\n**Liste des erreurs**\n", err[cols].round(3).to_markdown()]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- figures
def _figures(pred, cv, y, probs, out: Path, bins: int, temps: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for v in VARIANTS:
        pm = np.mean(probs[v], axis=0)
        f, t, _ = roc_curve(y, pm)
        r, p, _ = precision_recall_curve(y, pm)
        ax[0].plot(f, t, label=NAMES[v])
        ax[1].plot(r, p, label=f"{NAMES[v]} ({auprc(y, pm):.2f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=1)
    ax[1].axhline(y.mean(), color="k", ls=":", lw=1)
    ax[0].set(xlabel="taux de faux positifs", ylabel="taux de vrais positifs", title="ROC (test, ensemble des graines)")
    ax[1].set(xlabel="rappel", ylabel="précision", title="Précision-rappel (test)")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "roc_pr.png", dpi=130)
    plt.close(fig)

    te = pred[pred.split == "test"]
    fig, axes = plt.subplots(1, len(VARIANTS), figsize=(3.1 * len(VARIANTS), 3.3), sharey=True)
    for ax, v in zip(axes, VARIANTS):
        d = te[te.variant == v]
        pr = d.p.to_numpy()
        cal = np.concatenate([1 / (1 + np.exp(-g.logit.to_numpy() / temps[(v, s)])) for s, g in d.groupby("seed")])
        yy = d.y.to_numpy()
        for pp, lab, c in [(pr, f"brut (ECE {ece(yy, pr, bins):.2f})", "tab:red"),
                           (cal, f"température (ECE {ece(yy, cal, bins):.2f})", "tab:blue")]:
            rel = reliability(yy, pp, bins)
            ax.plot([r["conf"] for r in rel], [r["freq"] for r in rel], "o-", color=c, ms=3, label=lab)
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set(title=NAMES[v], xlabel="probabilité prédite")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("fréquence observée du stress")
    fig.suptitle("Diagrammes de fiabilité (test, 5 graines)")
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=130)
    plt.close(fig)

    if not cv.empty:
        fig, ax = plt.subplots(figsize=(9, 3.6))
        folds = sorted(cv.fold.unique())
        w = 0.16
        for i, v in enumerate(VARIANTS):
            m = [cv[(cv.variant == v) & (cv.fold == f)].fold_auprc.mean() for f in folds]
            sd = [cv[(cv.variant == v) & (cv.fold == f)].fold_auprc.std() for f in folds]
            ax.bar(np.arange(len(folds)) + (i - 2) * w, m, w, yerr=sd, label=NAMES[v], capsize=2)
        prev = [cv[(cv.variant == VARIANTS[0]) & (cv.fold == f)].fold_prevalence.mean() for f in folds]
        ax.scatter(np.arange(len(folds)), prev, marker="_", s=600, color="k", label="hasard (prévalence)", zorder=3)
        ax.set_xticks(range(len(folds)), folds)
        ax.set(ylabel="AUC-PR (saison retenue)", title="Validation croisée par saison (moyenne ± é.-t., 3 graines)")
        ax.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(out / "cv_by_season.png", dpi=130)
        plt.close(fig)


# ----------------------------------------------------------------------------- rapport
def _write_md(cfg, M: dict, ps: pd.DataFrame, out: Path, err_md: str) -> None:
    V = M["variants"]
    L = [f"# T5 — Protocole d'évaluation (test 2024-25 : {M['n_test']} échantillons, {M['n_stress_test']} stress, "
         f"hasard AUC-PR = {M['prevalence']:.3f})\n",
         f"Graines : {M['seeds']}. Seuil de décision choisi sur la validation. IC à 95 % : bootstrap stratifié "
         f"({cfg['t5']['eval']['bootstrap']} rééchantillonnages du test) de la moyenne sur les graines.\n",
         "## Performances\n",
         "| Modèle | AUC-PR test (moy. ± é.-t.) | IC 95 % | ROC-AUC | F1 stress | Rappel stress | F1 non-stress "
         "| ECE brute | ECE (température) | AUC-PR validation | AUC-PR validation croisée |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        a, ci = V[v], V[v]["ci95_auprc"]
        cvs = V[v]["cv_auprc"]
        L.append(f"| {NAMES[v]} | {fmt_ms(a['auprc']['mean'], a['auprc']['std'])} | [{ci['lo']:.3f} ; {ci['hi']:.3f}] | "
                 f"{fmt_ms(a['roc_auc']['mean'], a['roc_auc']['std'])} | {fmt_ms(a['f1']['mean'], a['f1']['std'])} | "
                 f"{fmt_ms(a['recall']['mean'], a['recall']['std'])} | "
                 f"{fmt_ms(a['f1_non_stress']['mean'], a['f1_non_stress']['std'])} | "
                 f"{fmt_ms(a['ece']['mean'], a['ece']['std'])} | "
                 f"{fmt_ms(a['ece_calibre']['mean'], a['ece_calibre']['std'])} | "
                 f"{fmt_ms(a['val_auprc']['mean'], a['val_auprc']['std'])} | "
                 f"{fmt_ms(cvs['mean'], cvs['std']) if cvs else '—'} |")
    L += [f"\n## Matrices de confusion (test, somme des {len(M['seeds'])} graines)\n",
          "| Modèle | VP | FN | FP | VN |", "|---|---|---|---|---|"]
    for v in VARIANTS:
        d = ps[ps.variant == v]
        L.append(f"| {NAMES[v]} | {d.test_tp.sum()} | {d.test_fn.sum()} | {d.test_fp.sum()} | {d.test_tn.sum()} |")
    L += [f"\n## Tests statistiques : {NAMES[M['fusion']]} contre les autres modèles\n",
          f"Meilleur unimodal (validation croisée) : **{NAMES[M['best_unimodal']]}** ; meilleure fusion simple : "
          f"**{NAMES[M['best_simple_fusion']]}**.\n",
          "| Comparé à | Δ AUC-PR test [IC 95 %] | p bootstrap | McNemar ensemble (b / c, p) | McNemar par graine (p) "
          "| Wilcoxon test, 5 graines (p) | Wilcoxon validation croisée, plis × graines (n, p) |",
          "|---|---|---|---|---|---|---|"]
    for o, t in M["tests"].items():
        b, me = t["bootstrap_apparie"], t["mcnemar_ensemble"]
        per_seed = ", ".join(f"{m['p_value']:.2f}" for m in t["mcnemar_par_graine"])
        wcv = t.get("wilcoxon_cv_plis_graines")
        wcv_s = "—" if not wcv else f"n = {wcv['n']}, Δ méd. {wcv['median_diff']:+.3f}, p = {wcv['p_value']:.3f}"
        L.append(f"| {NAMES[o]} | {b['diff']:+.3f} [{b['lo']:+.3f} ; {b['hi']:+.3f}] | {b['p_bootstrap']:.3f} | "
                 f"{me['b_A_juste_B_faux']} / {me['c_A_faux_B_juste']}, p = {me['p_value']:.3f} | {per_seed} | "
                 f"{t['wilcoxon_test_graines']['p_value']:.3f} | {wcv_s} |")
    L += ["\nb = la fusion a raison et l'autre modèle tort ; c = l'inverse. Avec 5 graines, le plus petit p possible "
          "d'un Wilcoxon bilatéral est 0,0625 : le test par plis × graines (15 paires) est le plus informatif.\n",
          "\n## Analyse d'erreurs\n", err_md]
    (out / "protocol.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    main(ap.parse_args().config)
