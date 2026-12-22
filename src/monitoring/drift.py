"""T6 — Partie D.2 : surveillance du modèle, période par période, contre une référence issue du TRAIN.

Référence (paquet du modèle, src/serving/export.py) : embeddings image et moyennes des canaux du train, moyennes
météo (30 jours) du train, probabilités calibrées de la validation.
Tests par période (journal des prédictions de l'API, minimisé) :
  - image (non tabulaire) : MMD² (noyau RBF, largeur = médiane des distances du train) entre embeddings de production
    et du train (p-valeur par permutation en information) ; écart de luminosité (moyenne des canaux de réflectance) ;
  - météo (tabulaire) : statistique de Kolmogorov-Smirnov par variable (moyenne sur 30 jours), maximum sur 9 ;
  - modalités manquantes : taux d'images et de séries météo absentes ou rejetées ;
  - prédictions : PSI des probabilités (10 classes définies par les déciles de la référence), taux de stress ;
  - performance réelle : rappel / précision / AUC-PR sur les `perf_window` dernières périodes étiquetées (feedback).
Seuils : calibrés sur la saison de validation (src/serving/export.py > calibrate_thresholds), stockés dans la
référence. Alerte après `consecutive` périodes en dérive ; manque d'image et performance : seuils fixes de
params.yaml > t6.monitoring (justifiés par la T5).

Usage (rapport hors ligne) : python -m src.monitoring.drift --log <journal.jsonl> --reference <reference.npz>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.common import get_logger, load_config

log = get_logger("monitoring.drift")


# ---------------------------------------------------------------------------------------------- tests
def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T, 0)


def rbf_bandwidth(x: np.ndarray, max_n: int = 500) -> float:
    """Largeur du noyau RBF : médiane des distances² entre points de la référence (fixe pour une version)."""
    x = x[np.random.default_rng(0).choice(len(x), min(len(x), max_n), replace=False)].astype(np.float64)
    d = _sqdist(x, x)
    return float(np.median(d[np.triu_indices(len(x), 1)]))


def _mmd_from_kernel(k: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    n, m = len(a), len(b)
    kxx, kyy, kxy = k[np.ix_(a, a)], k[np.ix_(b, b)], k[np.ix_(a, b)]
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                 - 2 * kxy.mean())


def mmd_stat(x: np.ndarray, y: np.ndarray, sigma2: float = None) -> float:
    """MMD² non biaisé (noyau RBF) entre référence x et production y."""
    z = np.concatenate([x, y]).astype(np.float64)
    k = np.exp(-_sqdist(z, z) / (sigma2 or rbf_bandwidth(x)))
    return _mmd_from_kernel(k, np.arange(len(x)), np.arange(len(x), len(z)))


def mmd_test(x: np.ndarray, y: np.ndarray, n_perm: int = 200, seed: int = 0, sigma2: float = None) -> tuple:
    """MMD² et p-valeur par permutation (H0 : même distribution que la référence)."""
    rng = np.random.default_rng(seed)
    z = np.concatenate([x, y]).astype(np.float64)
    k = np.exp(-_sqdist(z, z) / (sigma2 or rbf_bandwidth(x)))
    n, idx = len(x), np.arange(len(z))
    s0 = _mmd_from_kernel(k, idx[:n], idx[n:])
    perm = [rng.permutation(idx) for _ in range(n_perm)]
    ge = sum(_mmd_from_kernel(k, p[:n], p[n:]) >= s0 for p in perm)
    return s0, float((1 + ge) / (1 + n_perm))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    """AUC-PR (précision moyenne, même définition que sklearn.metrics.average_precision_score), sans scikit-learn
    pour garder l'image du service de monitoring légère."""
    order = np.argsort(-p, kind="mergesort")
    y, p = np.asarray(y)[order], np.asarray(p)[order]
    last = np.r_[np.where(np.diff(p))[0], len(p) - 1]              # dernier indice de chaque seuil distinct
    tp = np.cumsum(y)[last]
    prec, rec = tp / (last + 1), tp / max(y.sum(), 1)
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / max(len(cur), 1)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(((c - r) * np.log(c / r)).sum())


# ---------------------------------------------------------------------------------------------- données
def load_log(path) -> tuple:
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    pred = df[df["type"] == "prediction"].drop(columns=["label"], errors="ignore").copy()   # label : feedback
    fb = df[df["type"] == "feedback"][["request_id", "label"]] if "label" in df else pd.DataFrame(
        columns=["request_id", "label"])
    pred = pred.merge(fb.drop_duplicates("request_id", keep="last"), on="request_id", how="left")
    return pred.sort_values("ts").reset_index(drop=True), fb


def assign_periods(pred: pd.DataFrame, size: int) -> pd.DataFrame:
    """Période indiquée par le client (en-tête X-Period), sinon blocs consécutifs de `size` prédictions."""
    pred = pred.copy()
    given = pred["period"].notna() if "period" in pred else pd.Series(False, index=pred.index)
    pred["periode"] = pred.get("period")
    pred.loc[~given, "periode"] = [f"bloc{(i // size):04d}" for i in range(int((~given).sum()))]
    return pred


class Reference:
    def __init__(self, path):
        with np.load(path) as z:
            self.emb = z["emb_image"]
            self.chm = z["channel_means"]
            self.met = z["meteo_means"]
            self.prob = z["prob_val"]
            self.y_val = z["y_val"]
            self.thr = json.loads(str(z["thresholds"])) if "thresholds" in z.files else {}
        self.brightness = float(self.chm[:, :-1].mean())          # canaux de réflectance (NDVI exclu)
        self.sigma2 = self.thr.get("mmd_sigma2") or rbf_bandwidth(self.emb)


def evaluate(pred: pd.DataFrame, ref: Reference, M: dict, meteo_features: list) -> pd.DataFrame:
    """Une ligne par période : statistiques, p-valeurs et drapeaux de dérive."""
    out, labeled = [], []
    pred = assign_periods(pred, M["period_size"])
    for per, g in pred.groupby("periode", sort=True):
        if len(g) < M["min_period_size"]:
            continue
        miss = g["missing"].apply(lambda v: v or [])
        row = {"periode": per, "n": len(g), "version": g["model_version"].mode().iat[0],
               "manque_image": float(miss.apply(lambda v: "image" in v).mean()),
               "manque_meteo": float(miss.apply(lambda v: "meteo" in v).mean()),
               "taux_stress": float((g["prediction"] == "stress").mean()), "proba_moy": float(g["prob"].mean()),
               "psi_predictions": psi(ref.prob, g["prob"].to_numpy())}
        emb = [e for e in g.get("emb_image", pd.Series(dtype=object)) if isinstance(e, list)]
        if len(emb) >= 10:
            row["mmd2_image"], row["p_image"] = mmd_test(ref.emb, np.array(emb), M["n_permutations"],
                                                         sigma2=ref.sigma2)
            chm = np.array([c for c in g["channel_means"] if isinstance(c, list)])
            row["luminosite_delta"] = float(chm[:, :-1].mean() - ref.brightness)
        met = np.array([m for m in g.get("meteo_means", pd.Series(dtype=object)) if isinstance(m, list)])
        if len(met) >= 10:
            ks = [ks_2samp(ref.met[:, j], met[:, j]) for j in range(met.shape[1])]
            row["ks_meteo_max"] = float(max(k.statistic for k in ks))
            row["p_meteo_min"] = float(min(k.pvalue for k in ks))
            lim = ref.thr.get("ks_meteo_max", 1.0)
            row["meteo_variables_en_derive"] = ",".join(f for f, k in zip(meteo_features, ks) if k.statistic > lim)
        lab = g.dropna(subset=["label"]) if "label" in g else g.iloc[:0]
        row["n_etiquettes"] = len(lab)
        labeled.append(lab)
        win = pd.concat(labeled[-M["perf_window"]:])               # fenêtre glissante de périodes étiquetées
        if len(win) and win["label"].sum() >= M["min_labels_pos"]:
            y, yhat = win["label"].astype(int).to_numpy(), (win["prediction"] == "stress").to_numpy()
            row["rappel"] = float((yhat & (y == 1)).sum() / max((y == 1).sum(), 1))
            row["precision"] = float((yhat & (y == 1)).sum() / max(yhat.sum(), 1))
            row["auprc"] = average_precision(y, win["prob"].to_numpy())
        out.append(row)
    df = pd.DataFrame(out)
    if df.empty:
        return df
    T = ref.thr

    def col(name):
        return df[name] if name in df else pd.Series(np.nan, index=df.index)
    df["derive_image_contenu"] = col("mmd2_image") > T["mmd2_image"]
    df["derive_image_luminosite"] = (col("luminosite_delta") < T["luminosite_bas"]) | \
        (col("luminosite_delta") > T["luminosite_haut"])
    df["derive_image"] = df["derive_image_contenu"] | df["derive_image_luminosite"]
    df["derive_meteo"] = col("ks_meteo_max") > T["ks_meteo_max"]
    df["derive_predictions"] = df["psi_predictions"] > T["psi_predictions"]
    k = M["consecutive"]
    for t in ("image", "meteo", "predictions"):
        df[f"alerte_{t}"] = df[f"derive_{t}"].astype(int).rolling(k, min_periods=k).sum().fillna(0) >= k
    df["alerte_manque_image"] = df["manque_image"] > M["missing_image_alert"]
    df["alerte_performance"] = df.get("rappel", pd.Series(np.nan, index=df.index)) < M["recall_alert"]
    return df


ALERTS = ("image", "meteo", "predictions", "manque_image", "performance")


def plot(df: pd.DataFrame, M: dict, out: Path, T: dict, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(df))
    fig, ax = plt.subplots(2, 3, figsize=(14, 6.5))
    ax = ax.ravel()

    def mark(a, col):
        for i in np.where(df.get(col, pd.Series(False, index=df.index)).fillna(False))[0]:
            a.axvspan(i - 0.5, i + 0.5, color="#d62728", alpha=0.12, lw=0)
    ax[0].plot(x, df["mmd2_image"], "o-")
    ax[0].axhline(T["mmd2_image"], ls="--", c="k", lw=1)
    ax[0].set_title("Image : MMD² des embeddings")
    mark(ax[0], "alerte_image")
    ax[1].plot(x, df["luminosite_delta"], "o-", c="#9467bd")
    ax[1].axhspan(T["luminosite_bas"], T["luminosite_haut"], color="#2ca02c", alpha=0.12, lw=0)
    ax[1].set_title("Image : écart de luminosité (unités normalisées)")
    mark(ax[1], "alerte_image")
    ax[2].plot(x, df["ks_meteo_max"], "o-", c="#2ca02c")
    ax[2].axhline(T["ks_meteo_max"], ls="--", c="k", lw=1)
    ax[2].set_title("Météo : statistique KS max (9 variables)")
    mark(ax[2], "alerte_meteo")
    ax[3].plot(x, df["manque_image"], "o-", label="image")
    ax[3].plot(x, df["manque_meteo"], "s-", label="météo")
    ax[3].axhline(M["missing_image_alert"], ls="--", c="k", lw=1)
    ax[3].set_ylim(-0.05, 1.05)
    ax[3].set_title("Taux de modalités manquantes")
    ax[3].legend(fontsize=8)
    ax[4].plot(x, df["psi_predictions"], "o-", c="#ff7f0e", label="PSI")
    ax[4].plot(x, df["taux_stress"], "s-", c="#8c564b", label="taux de stress prédit")
    ax[4].axhline(T["psi_predictions"], ls="--", c="k", lw=1)
    ax[4].set_title("Dérive des prédictions")
    ax[4].legend(fontsize=8)
    mark(ax[4], "alerte_predictions")
    if "rappel" in df:
        ax[5].plot(x, df["rappel"], "o-", label="rappel")
        ax[5].plot(x, df["precision"], "s-", label="précision")
        ax[5].plot(x, df["auprc"], "^-", label="AUC-PR")
        ax[5].axhline(M["recall_alert"], ls="--", c="k", lw=1)
        ax[5].legend(fontsize=8)
        mark(ax[5], "alerte_performance")
    ax[5].set_title("Performance réelle (étiquettes reçues)")
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(df["periode"], rotation=60, fontsize=7)
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--log", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", default="reports/t6/drift")
    a = ap.parse_args()
    cfg = load_config(a.config)
    M = cfg["t6"]["monitoring"]
    pred, _ = load_log(a.log)
    ref = Reference(a.reference)
    df = evaluate(pred, ref, M, cfg["meteo"]["parameters"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "periodes.csv", index=False)
    plot(df, M, out / "derive.png", ref.thr)
    log.info("%d périodes évaluées -> %s", len(df), out)


if __name__ == "__main__":
    main()
