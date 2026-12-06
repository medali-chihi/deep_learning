"""Évaluation finale sur le TEST (une seule fois par modèle final) et tableau comparatif.

Pour chaque variante × graine : charge le meilleur point de contrôle (choisi sur la validation), applique le
seuil choisi sur la validation, calcule les métriques de test, puis les recalcule en masquant chaque
modalité (modèles multimodaux). Les métriques de test sont ajoutées au run MLflow correspondant.

Sorties : reports/metrics.json (métriques DVC), reports/results.md (tableau + modalités masquées),
          reports/plots/learning_curves.csv, reports/plots/test_scores.csv, reports/plots/*.png

Usage :
    python -m src.evaluate --config configs/params.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

from src.common import get_logger, load_config
from src.data.dataset import MultimodalDataset
from src.models.multimodal import MultimodalModel
from src.train import make_loader, predict, scores, set_seed

log = get_logger("evaluate")
METRICS = ["auprc", "f1", "recall", "roc_auc", "balanced_acc"]


def load_model(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = MultimodalModel(ck["model_cfg"], ck["variant"], ck["in_dims"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


def fmt(m: float, s: float) -> str:
    return "—" if np.isnan(m) else f"{m:.3f} ± {s:.3f}"


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    T, P = cfg["train"], cfg["paths"]
    set_seed(cfg["seed"], T.get("num_threads", 4))
    out_dir = Path(P["results_dir"])
    plots = out_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    test_all = MultimodalDataset(cfg, "test", modalities=("image", "meteo"))
    prevalence = float(test_all.items["label"].mean())
    log.info("Test : %d échantillons, %.1f %% de stress (AUC-PR d'un classifieur aléatoire = %.3f)",
             len(test_all), 100 * prevalence, prevalence)

    rows, curves, gates = [], [], []
    mlf = None
    try:
        import mlflow
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlf = mlflow
    except ImportError:
        pass

    for variant in T["variants"]:
        mods = cfg["model"]["variants"][variant]["modalities"]
        loader = make_loader(MultimodalDataset(cfg, "test", modalities=mods), 256, False, cfg["seed"])
        for seed in T["seeds"]:
            name = f"{variant}_s{seed}"
            model, ck = load_model(Path(P["models_dir"]) / f"{name}.pt")
            run = json.loads((Path(P["runs_dir"]) / f"{name}.json").read_text(encoding="utf-8"))
            p, y, g = predict(model, loader)
            s = scores(p, y, ck["threshold"])
            tn, fp, fn, tp = confusion_matrix(y, (p >= ck["threshold"]).astype(int), labels=[0, 1]).ravel()
            row = {"variant": variant, "seed": seed, **{f"test_{k}": v for k, v in s.items()},
                   "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                   "n_parameters": run["n_parameters"], "epoch_time_s": run["epoch_time_s"],
                   "best_epoch": run["best_epoch"], "val_auprc": run["val_auprc"]}
            if len(mods) > 1:                                         # modalité masquée au test
                for m in mods:
                    pm, ym, _ = predict(model, loader, drop=(m,))
                    row[f"test_auprc_sans_{m}"] = scores(pm, ym, ck["threshold"])["auprc"]
            if g is not None:
                gates.append({"variant": variant, "seed": seed, "gate_stress": float(g[y == 1].mean()),
                              "gate_non_stress": float(g[y == 0].mean()), "gate_mean": float(g.mean())})
            rows.append(row)
            curves += [{"variant": variant, "seed": seed, **h} for h in run["history"]]
            if mlf and ck.get("mlflow_run_id"):
                with mlf.start_run(run_id=ck["mlflow_run_id"]):
                    mlf.log_metrics({k: v for k, v in row.items()
                                     if k.startswith("test_") and isinstance(v, float) and not np.isnan(v)})
                    mlf.log_dict({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                                 "eval/confusion_matrix_test.json")
            log.info("%-14s AUC-PR test %.3f | F1 %.3f | rappel %.3f | TP=%d FP=%d FN=%d TN=%d",
                     name, s["auprc"], s["f1"], s["recall"], tp, fp, fn, tn)

    df = pd.DataFrame(rows)
    df.to_csv(plots / "test_scores.csv", index=False)
    pd.DataFrame(curves).to_csv(plots / "learning_curves.csv", index=False)
    agg = df.groupby("variant", sort=False).agg(["mean", "std"])

    metrics = {"test_prevalence": prevalence, "n_test": len(test_all), "seeds": T["seeds"], "variants": {}}
    for v in T["variants"]:
        a = agg.loc[v]
        metrics["variants"][v] = {c: {"mean": float(a[(c, "mean")]), "std": float(a[(c, "std")])}
                                  for c in df.columns if c not in ("variant", "seed") and (c, "mean") in a.index}
    if gates:
        metrics["gmu_gate"] = pd.DataFrame(gates).drop(columns="seed").groupby("variant").mean().to_dict("index")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    tags = {v: cfg["model"]["variants"][v]["tag"] for v in T["variants"]}
    lines = ["# Résultats sur le test (saison 2024-25) — moyenne ± écart-type sur "
             f"{len(T['seeds'])} graines\n",
             f"{len(test_all)} échantillons, {100 * prevalence:.1f} % de stress "
             f"(AUC-PR d'un classifieur aléatoire = {prevalence:.3f}). Seuil de décision choisi sur la validation.\n",
             "| Modèle | Modalités | AUC-PR (principale) | F1 stress | Rappel stress | ROC-AUC "
             "| Nb paramètres | Temps / époque |",
             "|---|---|---|---|---|---|---|---|"]
    for v in T["variants"]:
        a = agg.loc[v]
        mods = " + ".join(cfg["model"]["variants"][v]["modalities"])
        lines.append(f"| {v} ({tags[v]}) | {mods} | {fmt(a[('test_auprc', 'mean')], a[('test_auprc', 'std')])} | "
                     f"{fmt(a[('test_f1', 'mean')], a[('test_f1', 'std')])} | "
                     f"{fmt(a[('test_recall', 'mean')], a[('test_recall', 'std')])} | "
                     f"{fmt(a[('test_roc_auc', 'mean')], a[('test_roc_auc', 'std')])} | "
                     f"{int(a[('n_parameters', 'mean')]):,} | {a[('epoch_time_s', 'mean')]:.1f} s |".replace(",", " "))
    masked = [v for v in T["variants"] if ("test_auprc_sans_image", "mean") in agg.columns
              and not np.isnan(agg.loc[v][("test_auprc_sans_image", "mean")])]
    if masked:
        lines += ["\n## Modalité masquée au test (AUC-PR)\n",
                  "| Modèle | Complet | Sans image | Sans météo |", "|---|---|---|---|"]
        for v in masked:
            a = agg.loc[v]
            lines.append(f"| {v} | {fmt(a[('test_auprc', 'mean')], a[('test_auprc', 'std')])} | "
                         f"{fmt(a[('test_auprc_sans_image', 'mean')], a[('test_auprc_sans_image', 'std')])} | "
                         f"{fmt(a[('test_auprc_sans_meteo', 'mean')], a[('test_auprc_sans_meteo', 'std')])} |")
    if gates:
        gd = pd.DataFrame(gates)
        lines += ["\n## Porte GMU sur le test (part moyenne de l'image, z)\n",
                  f"Stress : {gd.gate_stress.mean():.3f} · non-stress : {gd.gate_non_stress.mean():.3f} "
                  f"· global : {gd.gate_mean.mean():.3f}"]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _plot_curves(pd.DataFrame(curves), plots / "learning_curves.png")
    log.info("Résultats : %s, %s", out_dir / "results.md", out_dir / "metrics.json")


def _plot_curves(df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    variants = list(dict.fromkeys(df["variant"]))
    fig, axes = plt.subplots(2, len(variants), figsize=(3.2 * len(variants), 5.4), sharex=True, squeeze=False)
    for j, v in enumerate(variants):
        for seed, g in df[df.variant == v].groupby("seed"):
            axes[0][j].plot(g.epoch, g.train_loss, color="tab:blue", alpha=0.6)
            axes[0][j].plot(g.epoch, g.val_loss, color="tab:orange", alpha=0.6)
            axes[1][j].plot(g.epoch, g.val_auprc, color="tab:green", alpha=0.6)
        axes[0][j].set_title(v)
        axes[1][j].set_xlabel("époque")
    axes[0][0].set_ylabel("perte (bleu train, orange val)")
    axes[1][0].set_ylabel("AUC-PR validation")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    main(parser.parse_args().config)
