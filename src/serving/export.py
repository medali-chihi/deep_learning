"""T6 — Partie A : paquet d'inférence du modèle final.

1. Graphe de service (PyTorch -> ONNX) : modèle final T5 (concaténation, graine 42) + modèle de repli météo seule,
   routés selon la présence de l'image (comportement étudié en T5, partie D) :
     image + météo -> fusion ; image seule -> fusion avec le jeton « météo absente » ; météo seule -> repli.
   Sorties : logit routé, logits de chaque branche, embeddings image / météo (monitoring de dérive).
2. Test de non-régression : sorties ONNX Runtime == sorties du modèle PyTorch d'origine (val + test, 3 modes,
   lot de 1 et lot complet), écart max <= t6.non_regression_atol.
3. Calibration et seuil par mode, sur la VALIDATION uniquement (règle déclarée dans params.yaml > t6.threshold) ;
   métriques de référence sur le test, rapportées pour information.
4. Référence du monitoring (train) : embeddings image, moyennes des canaux, moyennes météo ; probabilités de
   validation (dérive des prédictions).

Sorties : models/t6/package/{model.onnx, serving_config.json, reference.npz, MODEL_CARD.md}
          reports/t6/package/{package.json, package.md}
Usage   : python -m src.serving.export --config configs/params.yaml
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.common import get_logger, load_config
from src.serving.features import preprocessing_config
from src.t5.common import batches, final_path, fit_temperature, full_metrics, load_model, run_model, write_json
from src.train import file_md5, git_info

log = get_logger("serving.export")
ROUTES = ("fusion", "image_seule", "meteo_seule")
INPUTS = ["image", "meteo", "mask_image", "mask_meteo"]
OUTPUTS = ["logit", "logit_fusion", "logit_meteo", "emb_image", "emb_meteo"]


class ServingGraph(nn.Module):
    """Entrées toujours présentes (zéros si la modalité est absente) + masques de présence [B] (0 / 1)."""

    def __init__(self, fusion: nn.Module, fallback: nn.Module):
        super().__init__()
        self.fusion, self.fallback = fusion, fallback

    def forward(self, image, meteo, mask_image, mask_meteo):
        lengths = torch.ones_like(mask_meteo, dtype=torch.long) * meteo.shape[1]
        out = self.fusion({"image": image, "meteo": meteo}, {"image": mask_image, "meteo": mask_meteo}, lengths)
        logit_meteo = self.fallback({"meteo": meteo}, {"meteo": torch.ones_like(mask_meteo)}, lengths)["logit"]
        logit = torch.where(mask_image > 0.5, out["logit"], logit_meteo)
        emb_image = self.fusion.encoders["image"](image)
        emb_meteo = self.fusion.encoders["meteo"](meteo, lengths)
        return logit, out["logit"], logit_meteo, emb_image, emb_meteo


def data_version() -> dict:
    """Empreintes DVC (dvc.lock) des données traitées : lient la version du modèle à une version des données."""
    try:
        lock = yaml.safe_load(Path("dvc.lock").read_text(encoding="utf-8"))
    except OSError:
        return {}
    out = {}
    for st in lock.get("stages", {}).values():
        for o in st.get("outs", []):
            if o["path"] in ("data/processed/samples", "data/processed/splits"):
                out[o["path"]] = o.get("md5", "")
    return out


def pick_seed(cfg: dict, variant: str, rule) -> int:
    if rule != "best_val":
        return int(rule)
    per_seed = Path(cfg["t5"]["out_dir"]) / "eval" / "per_seed.csv"
    d = pd.read_csv(per_seed)
    d = d[d.variant == variant]
    return int(d.loc[d.val_auprc.idxmax(), "seed"])


def to_numpy_inputs(b: dict, route: str) -> dict:
    img, met = b["inputs"]["image"].numpy(), b["inputs"]["meteo"].numpy()
    n = img.shape[0]
    mi = np.ones(n, np.float32) if route != "meteo_seule" else np.zeros(n, np.float32)
    mm = np.ones(n, np.float32) if route != "image_seule" else np.zeros(n, np.float32)
    if route == "meteo_seule":
        img = np.zeros_like(img)
    if route == "image_seule":
        met = np.zeros_like(met)
    return {"image": img, "meteo": met, "mask_image": mi, "mask_meteo": mm}


def threshold_for_recall(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Plus grand seuil dont le rappel (p >= seuil) atteint `target` sur la validation."""
    pos = np.sort(p[y == 1])[::-1]
    if len(pos) == 0:                                               # validation sans cas positif (CI réduite)
        return 0.5
    k = int(np.ceil(target * len(pos)))
    return float(pos[max(k - 1, 0)])


def calibrate_thresholds(tr: dict, va: dict, M: dict) -> dict:
    """Seuils d'alerte calibrés sur une saison « normale » jamais vue à l'entraînement (validation 2023-24).

    Chaque nouvelle saison diffère du train (météo de l'année, prévalence) : un test statistique brut contre le train
    alerterait en permanence (mesuré en T6 : KS météo significatif dans 100 % des périodes de validation). On mesure
    donc la distribution des statistiques pour des périodes de `period_size` requêtes tirées de la validation
    (bootstrap) et l'on fixe le seuil au quantile 1 - alpha_calibration (fausses alertes ~1 % par période,
    ~0,01 % avec la règle des périodes consécutives). Le test n'intervient pas."""
    from scipy.stats import ks_2samp

    from src.monitoring.drift import mmd_stat, psi, rbf_bandwidth
    rng = np.random.default_rng(0)
    sigma2 = rbf_bandwidth(tr["emb"])
    n, B, a = M["period_size"], M["calibration_periods"], M["alpha_calibration"]
    lum_ref = float(tr["chm"][:, :-1].mean())
    stats = {"mmd2_image": [], "luminosite_delta": [], "ks_meteo_max": [], "psi_predictions": []}
    for _ in range(B):
        i = rng.choice(len(va["emb"]), n, replace=True)
        stats["mmd2_image"].append(mmd_stat(tr["emb"], va["emb"][i], sigma2))
        stats["luminosite_delta"].append(float(va["chm"][i, :-1].mean()) - lum_ref)
        stats["ks_meteo_max"].append(max(ks_2samp(tr["met"][:, j], va["met"][i, j]).statistic
                                         for j in range(tr["met"].shape[1])))
        stats["psi_predictions"].append(psi(va["prob"], va["prob"][i]))
    q = {k: np.asarray(v) for k, v in stats.items()}
    return {"alpha_calibration": a, "periodes_bootstrap": B, "taille_periode": n, "mmd_sigma2": sigma2,
            "mmd2_image": float(np.quantile(q["mmd2_image"], 1 - a)),
            "luminosite_bas": float(np.quantile(q["luminosite_delta"], a / 2)),
            "luminosite_haut": float(np.quantile(q["luminosite_delta"], 1 - a / 2)),
            "ks_meteo_max": float(np.quantile(q["ks_meteo_max"], 1 - a)),
            "psi_predictions": float(np.quantile(q["psi_predictions"], 1 - a))}


def attach_config(onnx_path: Path, conf: dict) -> None:
    """Embarque la configuration de service dans les métadonnées du modèle ONNX (lue par src/serving/model.py)."""
    import onnx
    m = onnx.load(str(onnx_path))
    m.metadata_props.add(key="serving_config", value=json.dumps(conf))
    onnx.save(m, str(onnx_path))


def export_onnx(graph: nn.Module, example: dict, path: Path, opset: int) -> None:
    args = tuple(torch.from_numpy(example[k]) for k in INPUTS)
    dyn = {k: {0: "batch"} for k in INPUTS + OUTPUTS}
    torch.onnx.export(graph, args, str(path), input_names=INPUTS, output_names=OUTPUTS, dynamic_axes=dyn,
                      opset_version=opset, dynamo=False)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    T6 = cfg["t6"]
    ch = T6["champion"]
    ckpt = final_path(cfg, ch["variant"], ch["seed"])
    fusion, ck_f = load_model(ckpt)
    build_package(cfg, fusion, ck_f, Path(T6["package_dir"]), Path(T6["out_dir"]) / "package",
                  {"variant": ch["variant"], "seed": ch["seed"], "origine": "T5 (modèle final)",
                   "trained_at": trained_at(cfg, ck_f.get("mlflow_run_id"), ckpt)})


def trained_at(cfg: dict, run_id, checkpoint) -> str:
    """Date de fin d'entraînement : run MLflow de T5 si disponible, sinon date du point de contrôle."""
    try:
        import mlflow

        from src.serving.registry import tracking_uri
        mlflow.set_tracking_uri(tracking_uri(cfg))
        ms = mlflow.get_run(run_id).info.end_time
        if ms:
            return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))
    except Exception:  # noqa: BLE001 — base MLflow absente (CI) : repli sur le fichier
        pass
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(Path(checkpoint).stat().st_mtime))


def build_package(cfg: dict, fusion, ck_f: dict, pkg: Path, rep: Path, source: dict, data: dict = None) -> dict:
    """Paquet d'inférence complet pour un modèle de fusion (champion T5 ou challenger réentraîné)."""
    import onnxruntime as ort

    T6 = cfg["t6"]
    pkg.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    fb_seed = pick_seed(cfg, T6["fallback"]["variant"], T6["fallback"]["seed"])
    fallback, ck_m = load_model(final_path(cfg, T6["fallback"]["variant"], fb_seed))
    fusion.eval()
    graph = ServingGraph(fusion, fallback).eval()
    log.info("Fusion %s + repli %s_s%s", source, T6["fallback"]["variant"], fb_seed)

    data = data or {s: batches(cfg, s)[1] for s in ("train", "val", "test")}
    onnx_path = pkg / "model.onnx"
    export_onnx(graph, to_numpy_inputs(data["val"][0], "fusion"), onnx_path, T6["onnx_opset"])
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def ort_run(b, route):
        return dict(zip(OUTPUTS, sess.run(None, to_numpy_inputs(b, route))))

    # ------------------------------------------------------------ 2. non-régression (modèles PyTorch d'origine)
    diffs, logits, ys = {}, {s: {r: [] for r in ROUTES} for s in ("val", "test")}, {}
    for s in ("val", "test"):
        ys[s] = np.concatenate([b["y"].numpy() for b in data[s]])
        ref = {"fusion": run_model(fusion, data[s])["logit"],
               "image_seule": run_model(fusion, data[s], drop=("meteo",))["logit"],
               "meteo_seule": run_model(fallback, data[s])["logit"]}
        for r in ROUTES:
            got = np.concatenate([ort_run(b, r)["logit"] for b in data[s]])
            logits[s][r] = got
            diffs[f"{s}/{r}"] = float(np.abs(got - ref[r]).max())
    # lot de 1 (axe dynamique) sur quelques échantillons
    b = data["test"][0]
    one = {k: v[:1] for k, v in to_numpy_inputs(b, "fusion").items()}
    diffs["lot_de_1"] = float(abs(sess.run(["logit"], one)[0][0] - logits["test"]["fusion"][0]))
    worst = max(diffs.values())
    ok = worst <= T6["non_regression_atol"]
    log.info("Non-régression ONNX vs PyTorch : écart max %.2e (tolérance %.0e) -> %s", worst,
             T6["non_regression_atol"], "OK" if ok else "ÉCHEC")
    if not ok:
        raise SystemExit(f"Non-régression échouée : {diffs}")

    # ------------------------------------------------------------ 3. calibration + seuil (validation) par mode
    pol = T6["threshold"]
    routes = {}
    for r in ROUTES:
        lv, lt = logits["val"][r], logits["test"][r]
        t = fit_temperature(lv, ys["val"])
        pv, pt = 1 / (1 + np.exp(-lv / t)), 1 / (1 + np.exp(-lt / t))
        thr = threshold_for_recall(ys["val"], pv, pol["recall_target"])
        mv, mt = full_metrics(ys["val"], pv, thr), full_metrics(ys["test"], pt, thr)
        keep = ("auprc", "roc_auc", "precision", "recall", "f1", "ece", "tp", "fp", "fn", "tn")
        routes[r] = {"temperature": round(t, 4), "threshold": round(thr, 4),
                     "val": {k: mv[k] for k in keep}, "test": {k: mt[k] for k in keep}}
        log.info("%-12s T=%.2f seuil=%.3f | val AUC-PR %.3f rappel %.2f | test AUC-PR %.3f rappel %.2f précision %.2f",
                 r, t, thr, mv["auprc"], mv["recall"], mt["auprc"], mt["recall"], mt["precision"])
    t5_thr = ck_f.get("threshold", 0.5)
    t5_rule = full_metrics(ys["test"], 1 / (1 + np.exp(-logits["test"]["fusion"])), t5_thr)

    # ------------------------------------------------------------ 4. référence du monitoring (train)
    def monitoring_features(split: str) -> dict:
        emb, chm, prob = [], [], []
        for b in data[split]:
            o = ort_run(b, "fusion")
            emb.append(o["emb_image"])
            prob.append(1 / (1 + np.exp(-o["logit"] / routes["fusion"]["temperature"])))
            img = b["inputs"]["image"].numpy()
            v = img[:, -1:]                                          # masque des pixels clairs
            chm.append((img[:, :-1] * v).sum((2, 3)) / np.maximum(v.sum((2, 3)), 1))
        ds = batches(cfg, split)[0]
        met = []
        for i in range(len(ds)):
            with np.load(ds.dir / ds.items.iloc[i].sample_file) as z:
                met.append(z["meteo"].mean(0))
        return {"emb": np.concatenate(emb).astype(np.float32), "chm": np.concatenate(chm).astype(np.float32),
                "met": np.stack(met).astype(np.float32), "prob": np.concatenate(prob).astype(np.float32)}

    tr, va = monitoring_features("train"), monitoring_features("val")
    thresholds = calibrate_thresholds(tr, va, cfg["t6"]["monitoring"])
    np.savez_compressed(pkg / "reference.npz", emb_image=tr["emb"], channel_means=tr["chm"], meteo_means=tr["met"],
                        prob_val=va["prob"], y_val=ys["val"].astype(np.int8),
                        thresholds=json.dumps(thresholds))
    log.info("Seuils du monitoring (calibrés sur la saison de validation) : %s", thresholds)

    # ------------------------------------------------------------ configuration embarquée
    stats = json.loads((Path(cfg["paths"]["splits_dir"]) / "norm_stats.json").read_text(encoding="utf-8"))
    g = git_info()
    conf = {
        "name": T6["registry_name"], "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": g["git_commit"], "git_dirty": g["git_dirty"], "dvc_lock_md5": file_md5("dvc.lock"),
        "data_version": data_version(),
        "champion": {**source, "t5_run_id": ck_f.get("mlflow_run_id"), "t5_threshold": t5_thr},
        "fallback": {"variant": T6["fallback"]["variant"], "seed": fb_seed, "t5_run_id": ck_m.get("mlflow_run_id")},
        "labels": {"0": "pas_de_stress", "1": "stress"},
        "inputs": {"image_shape": list(data["val"][0]["inputs"]["image"].shape[1:]),
                   "meteo_shape": list(data["val"][0]["inputs"]["meteo"].shape[1:]),
                   "image_channels": stats["image"]["channels"], "meteo_features": stats["meteo"]["features"]},
        "norm_stats": stats, "preprocessing": preprocessing_config(cfg),
        "threshold_policy": pol, "routes": routes,
        "onnx": {"opset": T6["onnx_opset"], "inputs": INPUTS, "outputs": OUTPUTS},
        "non_regression": {"max_abs_diff": worst, "atol": T6["non_regression_atol"], "details": diffs},
    }
    write_json(pkg / "serving_config.json", conf)
    attach_config(onnx_path, conf)                                  # configuration aussi dans le modèle ONNX
    card = Path(cfg["t5"]["out_dir"]) / "MODEL_CARD.md"
    base = card.read_text(encoding="utf-8") if card.exists() else "# Fiche modèle\n"
    text = base.rstrip() + "\n\n" + _deployment_card(cfg, conf, thresholds) + "\n"
    (pkg / "MODEL_CARD.md").write_text(text, encoding="utf-8")
    (rep / "MODEL_CARD.md").write_text(text, encoding="utf-8")       # copie versionnée avec Git

    size_mb = onnx_path.stat().st_size / 2 ** 20
    summary = {"onnx_size_mb": round(size_mb, 3), "non_regression": conf["non_regression"], "routes": routes,
               "t5_threshold_on_test": {k: t5_rule[k] for k in ("precision", "recall", "f1", "tp", "fn")},
               "fallback_seed": fb_seed, "data_version": conf["data_version"], "git_commit": g["git_commit"]}
    write_json(rep / "package.json", summary)
    _write_md(summary, rep / "package.md")
    log.info("Paquet écrit dans %s (ONNX %.2f Mo)", pkg, size_mb)
    return summary


def _deployment_card(cfg: dict, conf: dict, thr: dict) -> str:
    """Section « déploiement et surveillance » ajoutée à la fiche modèle de T5 (partie E)."""
    T6, M = cfg["t6"], cfg["t6"]["monitoring"]
    rows = "\n".join(
        f"| {r} | {v['temperature']:.2f} | {v['threshold']:.3f} | {v['val']['recall']:.2f} | "
        f"{v['test']['auprc']:.3f} | {v['test']['recall']:.2f} | {v['test']['precision']:.2f} |"
        for r, v in conf["routes"].items())
    return "\n".join([
        "## Déploiement et surveillance (T6)", "",
        f"- **Format servi** : ONNX (opset {T6['onnx_opset']}), exécuté par ONNX Runtime sans PyTorch ; "
        f"non-régression contre PyTorch : écart max des logits {conf['non_regression']['max_abs_diff']:.1e} "
        f"(tolérance {T6['non_regression_atol']:.0e}).",
        f"- **Traçabilité** : registre MLflow `{T6['registry_name']}`, alias `{T6['alias']}` ; commit Git "
        f"`{conf['git_commit'][:10]}`, empreinte de `dvc.lock` `{conf['dvc_lock_md5'][:10]}` "
        "(tags de la version dans le registre).",
        f"- **Modalité manquante** : météo absente -> même modèle avec le jeton appris ; image absente ou "
        f"rejetée (nuages, sans données) -> repli `{T6['fallback']['variant']}` (graine {conf['fallback']['seed']}). "
        "La réponse indique toujours les modalités utilisées.",
        f"- **Seuil de décision** : remplace le seuil de T5 (0,954, rappel nul au test). Par mode, plus grand "
        f"seuil gardant un rappel ≥ {T6['threshold']['recall_target']} **sur la validation** ; le test ne sert "
        "qu'à le vérifier.", "",
        "| mode | température | seuil | rappel val | AUC-PR test | rappel test | précision test |",
        "|---|---|---|---|---|---|---|", rows, "",
        "- **Surveillance** (service `monitor`, Prometheus, Grafana), par période de "
        f"{M['period_size']} prédictions, alerte après {M['consecutive']} périodes de suite au-delà du seuil :",
        f"  MMD² des embeddings image > {thr['mmd2_image']:.3f} ; luminosité hors "
        f"[{thr['luminosite_bas']:.3f} ; {thr['luminosite_haut']:.3f}] ; KS max météo > {thr['ks_meteo_max']:.3f} ; "
        f"PSI des probabilités > {thr['psi_predictions']:.2f} ; images manquantes > {M['missing_image_alert']:.0%} ; "
        f"rappel glissant ({M['perf_window']} périodes, labels différés) < {M['recall_alert']}.",
        "  Seuils = quantile 99 % de la statistique sur des périodes tirées de la saison de validation : une saison "
        "normale déclenche donc ~1 % de fausses alertes par statistique.",
        "- **Réentraînement** : alerte -> ajustement fin sur les nouvelles données (DVC) -> challenger comparé au "
        "champion sur la validation propre et dérivée -> promotion de l'alias seulement si les critères sont "
        "remplis ; l'ancienne version garde l'alias `precedent` (retour arrière en une commande).",
        f"- **Données personnelles** : journal minimisé (ni image, ni coordonnées, ni identifiant de parcelle), "
        f"conservé {T6['api']['retention_days']} jours ; voir `docs/IA_RESPONSABLE.md`.",
    ])


def _write_md(s: dict, out: Path) -> None:
    rows = []
    for r, v in s["routes"].items():
        rows.append({"mode": r, "température": v["temperature"], "seuil": v["threshold"],
                     "val AUC-PR": round(v["val"]["auprc"], 3), "val rappel": round(v["val"]["recall"], 3),
                     "test AUC-PR": round(v["test"]["auprc"], 3), "test rappel": round(v["test"]["recall"], 3),
                     "test précision": round(v["test"]["precision"], 3), "test F1": round(v["test"]["f1"], 3)})
    t5 = s["t5_threshold_on_test"]
    lines = ["# T6 — Paquet d'inférence (partie A)", "",
             f"- Modèle ONNX : {s['onnx_size_mb']} Mo ; repli météo seule : graine {s['fallback_seed']}.",
             f"- Non-régression ONNX Runtime vs PyTorch : écart max des logits "
             f"{s['non_regression']['max_abs_diff']:.2e} (tolérance {s['non_regression']['atol']:.0e}).",
             f"- Version des données (dvc.lock) : {s['data_version']}", "",
             "## Seuils par mode (choisis sur la validation : rappel ≥ cible)", "",
             pd.DataFrame(rows).to_markdown(index=False), "",
             f"Seuil T5 (F1 max, 0,954) appliqué au test : rappel {t5['recall']:.2f}, précision {t5['precision']:.2f} "
             f"({t5['tp']} vrais positifs sur {t5['tp'] + t5['fn']}).", ""]
    out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    main(parser.parse_args().config)
