"""T5, partie F : sélection du modèle final, mesure de latence et de taille, compression, registre MLflow et
fiche modèle (model card).

Règle de sélection (déclarée dans params.yaml > t5.selection, AVANT de lire les résultats ; le test n'y entre pas) :
  1. Éligibilité (déploiement T6, CPU) : latence p95 (1 échantillon) ≤ max_latency_p95_ms et taille ≤ max_size_mb.
  2. Critère principal : AUC-PR moyenne de la validation croisée par saison (5 saisons × 3 graines).
  3. Modèles à moins de `tie_auprc` du meilleur : égalité, départagée par le score de robustesse sur la
     VALIDATION (modalité absente à 50 % + corruptions d'intensité moyenne), puis par le nombre de paramètres.
  Graine déployée : meilleure AUC-PR de validation parmi les 5 ; probabilités recalibrées par une température
  ajustée sur la validation ; seuil de décision choisi sur la validation.

Sorties : reports/t5/selection/ (selection.json, selection.md, latency.csv) et reports/t5/MODEL_CARD.md ;
modèle enregistré dans le registre MLflow (alias « champion »).

Usage :
    python -m src.t5.select --config configs/params.yaml
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common import get_logger, load_config
from src.t5.common import (
    VARIANTS,
    auprc,
    batches,
    final_path,
    fit_temperature,
    load_model,
    out_dir,
    run_model,
    write_json,
)
from src.train import file_md5, git_info

log = get_logger("t5.select")
NAMES = {"image_only": "Image seule", "meteo_only": "Météo seule", "late": "Fusion tardive",
         "concat": "Concaténation", "gmu": "GMU"}


@torch.no_grad()
def latency(model, b1: dict, threads: int, n: int = 300, warmup: int = 20) -> dict:
    torch.set_num_threads(threads)
    model.eval()
    for _ in range(warmup):
        model(b1["inputs"], b1["mask"], b1["lengths"])
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        model(b1["inputs"], b1["mask"], b1["lengths"])
        ts.append(1000 * (time.perf_counter() - t0))
    return {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95))}


def state_size_mb(model) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 2 ** 20


def first_sample(b: dict) -> dict:
    return {"inputs": {k: v[:1] for k, v in b["inputs"].items()}, "mask": {k: v[:1] for k, v in b["mask"].items()},
            "lengths": b["lengths"][:1]}


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    S, T5 = cfg["t5"]["selection"], cfg["t5"]
    out = out_dir(cfg, "selection")
    base = Path(T5["out_dir"])
    M = json.loads((base / "eval" / "metrics.json").read_text(encoding="utf-8"))
    R = json.loads((base / "robustness" / "summary.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(base / "eval" / "predictions.csv")

    # --------------------------------------------------------------- mesures par variante
    rows = []
    _, bl = batches(cfg, "val", ("image", "meteo"), batch_size=64)
    b1 = first_sample(bl[0])
    for v in VARIANTS:
        model, _ = load_model(final_path(cfg, v, T5["seeds"][0]))
        lat1, lat4 = latency(model, b1, 1), latency(model, b1, 4)
        V = M["variants"][v]
        cvm = (V.get("cv_auprc") or {}).get("mean", float("nan"))
        rows.append({"variant": v, "cv_auprc": cvm, "val_auprc": V["val_auprc"]["mean"],
                     "robustesse_val": R["score_val"][v], "n_parametres": model.n_parameters(),
                     "taille_mo": state_size_mb(model), "latence_p50_ms_1thread": lat1["p50_ms"],
                     "latence_p95_ms_1thread": lat1["p95_ms"], "latence_p50_ms_4threads": lat4["p50_ms"],
                     "latence_p95_ms_4threads": lat4["p95_ms"],
                     "test_auprc": V["auprc"]["mean"], "robustesse_test": R["score_test"][v]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "latency.csv", index=False)

    # --------------------------------------------------------------- règle de sélection
    df["eligible"] = (df.latence_p95_ms_1thread <= S["max_latency_p95_ms"]) & (df.taille_mo <= S["max_size_mb"])
    el = df[df.eligible]
    key = "cv_auprc" if el.cv_auprc.notna().all() else "val_auprc"
    best = el[key].max()
    tied = el[el[key] >= best - S["tie_auprc"]].sort_values(["robustesse_val", "n_parametres"],
                                                            ascending=[False, True])
    chosen = tied.iloc[0].variant
    steps = [f"Éligibles (latence p95 ≤ {S['max_latency_p95_ms']} ms, taille ≤ {S['max_size_mb']} Mo) : "
             f"{', '.join(NAMES[v] for v in el.variant)}.",
             f"Meilleure AUC-PR ({'validation croisée' if key == 'cv_auprc' else 'validation'}) : {best:.3f} ; "
             f"à égalité (écart ≤ {S['tie_auprc']}) : {', '.join(NAMES[v] for v in tied.variant)}.",
             f"Départage par la robustesse (validation) puis la taille : **{NAMES[chosen]}**."]

    vp = pred[(pred.variant == chosen) & (pred.split == "val")]
    seed = int(vp.groupby("seed").apply(lambda d: auprc(d.y.to_numpy(), d.p.to_numpy())).idxmax())
    model, ck = load_model(final_path(cfg, chosen, seed))
    vs = vp[vp.seed == seed]
    temp = fit_temperature(vs.logit.to_numpy(), vs.y.to_numpy())
    ts = pred[(pred.variant == chosen) & (pred.split == "test") & (pred.seed == seed)]
    test_auprc = auprc(ts.y.to_numpy(), ts.p.to_numpy())

    # --------------------------------------------------------------- compression (bonus) : quantification dynamique
    q = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear, torch.nn.GRU}, dtype=torch.qint8)
    comp = {}
    for name, mdl in (("float32", model), ("int8 dynamique", q)):
        accs = {}
        for split in ("val", "test"):
            ds, bs = batches(cfg, split, cfg["model"]["variants"][chosen]["modalities"])
            accs[split] = auprc(ds.items.label.to_numpy(), run_model(mdl, bs)["p"])
        comp[name] = {"taille_mo": state_size_mb(mdl), **latency(mdl, b1, 1), "val_auprc": accs["val"],
                      "test_auprc": accs["test"]}
    torch.set_num_threads(cfg["train"].get("num_threads", 4))

    # --------------------------------------------------------------- sous-groupes (test, graine déployée)
    items = pd.read_csv(Path(cfg["paths"]["splits_dir"]) / "test.csv")
    items["region"] = items.site_id.str.split("_").str[0]
    items["mois"] = pd.to_datetime(items.date).dt.month
    sg = items.merge(ts[["sample_id", "p"]], on="sample_id")
    sg["pred"] = (sg.p >= ck["threshold"]).astype(int)
    sub = []
    for col in ("region", "mois"):
        for k, g in sg.groupby(col):
            pos = g.label == 1
            sub.append({"groupe": f"{col} = {k}", "n": len(g), "n_stress": int(pos.sum()),
                        "auprc": auprc(g.label.to_numpy(), g.p.to_numpy()),
                        "rappel_stress": float(g[pos].pred.mean()) if pos.any() else float("nan"),
                        "taux_fausses_alertes": float(g[~pos].pred.mean()) if (~pos).any() else float("nan")})
    sub = pd.DataFrame(sub)

    sel = {"variant": chosen, "seed": seed, "rule_key": key, "steps": steps, "threshold": ck["threshold"],
           "temperature": temp, "test_auprc_seed": test_auprc, "compression": comp,
           "table": df.to_dict("records"), "subgroups": sub.to_dict("records")}

    # --------------------------------------------------------------- registre MLflow
    sel["registry"] = register(cfg, model, ck, chosen, seed, temp, sel, M)
    write_json(out / "selection.json", sel)
    _write_md(df, sel, out)
    model_card(cfg, sel, M, R, sub, out.parent)
    log.info("Modèle final : %s graine %d (registre %s)", chosen, seed, sel["registry"])


def register(cfg, model, ck, variant, seed, temp, sel, M) -> dict:
    import mlflow
    from mlflow.tracking import MlflowClient
    S = cfg["t5"]["selection"]
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["t5"]["experiments"]["final"])
    V = M["variants"][variant]
    try:
        with mlflow.start_run(run_name=f"modele_final_{variant}_s{seed}") as run:
            mlflow.set_tags({"stage": "selection", "variant": variant, "author": cfg["mlflow"]["author"],
                             **git_info(), "dvc_lock_md5": file_md5("dvc.lock"),
                             "data_splits_md5": file_md5(Path(cfg["paths"]["splits_dir"]) / "train.csv"),
                             "source_run_id": ck.get("mlflow_run_id") or ""})
            mlflow.log_params({"variant": variant, "seed": seed, "threshold": round(ck["threshold"], 4),
                               "temperature": round(temp, 4), "selection_rule": sel["rule_key"]})
            mlflow.log_metrics({"val_auprc_moyen": V["val_auprc"]["mean"], "test_auprc_moyen": V["auprc"]["mean"],
                                "test_auprc_graine": sel["test_auprc_seed"],
                                **({"cv_auprc": V["cv_auprc"]["mean"]} if V.get("cv_auprc") else {})})
            mlflow.log_dict({"model_cfg": ck["model_cfg"], "train_cfg": ck.get("train_cfg"),
                             "threshold": ck["threshold"], "temperature": temp, "in_dims": ck["in_dims"]},
                            "config/modele.json")
            mlflow.log_artifact(str(final_path(cfg, variant, seed)), "checkpoint")
            mlflow.log_artifact(str(Path(cfg["paths"]["splits_dir"]) / "norm_stats.json"), "preprocessing")
            info = mlflow.pytorch.log_model(model, name="model", registered_model_name=S["registry_name"],
                                            code_paths=["src"], pip_requirements=["torch==2.8.0", "numpy==2.0.2"])
            client = MlflowClient()
            version = info.registered_model_version
            client.set_registered_model_alias(S["registry_name"], "champion", version)
            client.set_model_version_tag(S["registry_name"], version, "data_version_dvc_lock", file_md5("dvc.lock"))
            return {"name": S["registry_name"], "version": str(version), "alias": "champion",
                    "run_id": run.info.run_id}
    except Exception as e:  # pragma: no cover - registre indisponible (CI)
        log.warning("Registre MLflow non mis à jour : %s", e)
        return {"name": S["registry_name"], "error": str(e)}


def _write_md(df: pd.DataFrame, sel: dict, out: Path) -> None:
    t = df.copy()
    t["variant"] = t.variant.map(NAMES)
    cols = ["variant", "cv_auprc", "val_auprc", "robustesse_val", "latence_p50_ms_1thread", "latence_p95_ms_1thread",
            "taille_mo", "n_parametres", "eligible", "test_auprc"]
    L = ["# T5 — Sélection du modèle final\n", "## Critères (déclarés avant les résultats)\n",
         "1. Éligibilité : latence p95 CPU (1 échantillon, 1 thread) et taille du modèle sous les seuils.",
         "2. Performance : AUC-PR de la validation croisée par saison (données de développement uniquement).",
         "3. Égalité (écart ≤ seuil) : robustesse sur la validation, puis complexité (nombre de paramètres).\n",
         "## Tableau\n", t[cols].round(3).to_markdown(index=False),
         "\n(`test_auprc` est rapporté pour information : il n'intervient pas dans la règle.)\n",
         "## Décision\n"] + [f"- {s}" for s in sel["steps"]] + [
         f"- Graine déployée : {sel['seed']} (meilleure AUC-PR de validation), seuil {sel['threshold']:.3f}, "
         f"température {sel['temperature']:.2f}.",
         "\n## Compression (bonus) : quantification dynamique int8 (couches linéaires et GRU)\n",
         pd.DataFrame(sel["compression"]).T.round(4).to_markdown(),
         f"\n## Registre MLflow\n\n{sel['registry']}\n"]
    (out / "selection.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def model_card(cfg, sel, M, R, sub: pd.DataFrame, out: Path) -> None:
    v = sel["variant"]
    V = M["variants"][v]
    row = next(r for r in sel["table"] if r["variant"] == v)
    ci = V["ci95_auprc"]
    L = [f"# Fiche modèle — {NAMES[v]} (projet 7, stress hydrique du blé)\n",
         f"Version : registre MLflow `{sel['registry'].get('name')}` v{sel['registry'].get('version', '?')} "
         f"(alias `champion`), graine {sel['seed']}, tag Git `task5`, données = `dvc.lock` du même commit.\n",
         "## Usage prévu\n",
         "Signaler, pour une parcelle céréalière du nord-ouest tunisien (Béja, Jendouba), un risque de stress "
         "hydrique à une date de passage Sentinel-2 (saison novembre → mai), à partir du patch image 640 m × 640 m "
         "et des 30 jours de météo / humidité du sol qui précèdent. Outil d'aide à la surveillance et "
         "d'enseignement ; **non validé pour une décision agronomique** (le label est une règle, pas une mesure "
         "de terrain). Hors domaine : autres régions, autres cultures, été, images non Sentinel-2 L2A.\n",
         "## Données\n",
         "Sentinel-2 L2A (Earth Search), NASA POWER, ESA WorldCover (voir `data/DATA_CARD.md`). 720 échantillons "
         "(12 sites, 2019-2025) ; entraînement 2019-2023 (475), validation 2023-24 (111), test 2024-25 (134, "
         f"{M['n_stress_test']} stress). Label : NDMI < 40ᵉ percentile du mois ET pluie 30 j < 50 mm.\n",
         "## Modèle\n",
         f"Variante `{v}` ({' + '.join(cfg['model']['variants'][v]['modalities'])}), "
         f"{format(int(row['n_parametres']), ',').replace(',', ' ')} "
         f"paramètres, {row['taille_mo']:.2f} Mo, latence CPU 1 thread p50 {row['latence_p50_ms_1thread']:.1f} ms / "
         f"p95 {row['latence_p95_ms_1thread']:.1f} ms. Hyperparamètres : recherche Optuna (voir "
         f"`reports/t5/hpo/{v}_best.json`). Seuil de décision {sel['threshold']:.3f} (choisi sur la validation) ; "
         f"probabilités calibrées par une température {sel['temperature']:.2f}.\n",
         "## Performances (test 2024-25, jamais utilisé pour les choix)\n",
         "| Mesure | Valeur |", "|---|---|",
         f"| AUC-PR ({len(M['seeds'])} graines) | {V['auprc']['mean']:.3f} ± {V['auprc']['std']:.3f} (IC 95 % [{ci['lo']:.3f} ; "
         f"{ci['hi']:.3f}], hasard {M['prevalence']:.3f}) |",
         f"| ROC-AUC | {V['roc_auc']['mean']:.3f} ± {V['roc_auc']['std']:.3f} |",
         f"| F1 / rappel / précision (stress) | {V['f1']['mean']:.3f} / {V['recall']['mean']:.3f} / "
         f"{V['precision']['mean']:.3f} |",
         f"| ECE brute → après température | {V['ece']['mean']:.3f} → {V['ece_calibre']['mean']:.3f} |",
         f"| AUC-PR validation croisée par saison | "
         f"{(V.get('cv_auprc') or {}).get('mean', float('nan')):.3f} ± {(V.get('cv_auprc') or {}).get('std', float('nan')):.3f} |",
         "\n**Par sous-groupe (graine déployée)**\n", sub.round(3).to_markdown(index=False),
         "\n## Robustesse\n",
         f"Score de robustesse (50 % de modalité absente + corruptions moyennes) : test {R['score_test'][v]:.3f} "
         f"(propre : {R['clean_test'][v]:.3f}). Détails : `reports/t5/robustness/robustness.md`.\n",
         "## Limites, risques et biais\n",
         "- Label construit (NDMI + pluie), sans vérité terrain ; la pluie entre dans le label, ce qui favorise la "
         "météo.",
         "- Météo NASA POWER à maille ≈ 50 km : environ 4 séries distinctes pour 12 sites.",
         "- Peu de données : 16 cas de stress au test ; les scores varient fortement d'une saison à l'autre "
         "(validation croisée), et d'une graine à l'autre.",
         "- Images nuageuses (31 %) exclues à la collecte : le modèle n'a vu que des jours clairs.",
         "- Risque d'usage : une fausse alerte peut entraîner une irrigation inutile, un stress manqué une perte "
         "de rendement ; garder un humain dans la boucle et surveiller la dérive des saisons (T6)."]
    (out / "MODEL_CARD.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    main(ap.parse_args().config)
