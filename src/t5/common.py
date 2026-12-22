"""Outils partagés par les étapes de la tâche 5 : configuration optimisée, chargement des modèles, prédictions,
métriques complémentaires (calibration) et tests statistiques (bootstrap, McNemar, Wilcoxon)."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

from src.data.dataset import MultimodalDataset
from src.models.multimodal import MultimodalModel
from src.train import make_loader

VARIANTS = ["image_only", "meteo_only", "late", "concat", "gmu"]
MULTI = ["late", "concat", "gmu"]


# ----------------------------------------------------------------------------- configuration
def set_path(d: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def get_path(d: dict, dotted: str, default=None):
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def out_dir(cfg: dict, *parts) -> Path:
    p = Path(cfg["t5"]["out_dir"], *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def best_params(cfg: dict, variant: str) -> dict:
    path = Path(cfg["t5"]["out_dir"]) / "hpo" / f"{variant}_best.json"
    return json.loads(path.read_text(encoding="utf-8"))["params"]


def tuned_cfg(cfg: dict, variant: str, final: bool = True) -> dict:
    """Configuration de base + meilleurs hyperparamètres trouvés par Optuna pour `variant`."""
    c = copy.deepcopy(cfg)
    for k, v in best_params(cfg, variant).items():
        set_path(c, k, v)
    if final:
        c["train"]["epochs"] = cfg["t5"]["final"]["epochs"]
        c["train"]["early_stopping_patience"] = cfg["t5"]["final"]["early_stopping_patience"]
    return c


def apply_overrides(cfg: dict, variant: str, overrides: dict) -> tuple:
    """Ablation : renvoie (cfg modifiée, variante entraînée). Clés spéciales : `variant` (changer de modalités),
    `fusion` (remplacer le module de fusion), valeur `flip` (porte GMU vecteur <-> scalaire)."""
    c = copy.deepcopy(cfg)
    v = overrides.get("variant", variant)
    for k, val in overrides.items():
        if k == "variant":
            continue
        if k == "fusion":
            c["model"]["variants"][v] = {**c["model"]["variants"][v], "fusion": val}
            continue
        if val == "flip":
            cur = get_path(c, k, "vector")
            val = "scalar" if cur == "vector" else "vector"
        set_path(c, k, val)
    return c, v


# ----------------------------------------------------------------------------- modèles et prédictions
def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = MultimodalModel(ck["model_cfg"], ck["variant"], ck["in_dims"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


def final_path(cfg: dict, variant: str, seed: int) -> Path:
    return Path(cfg["t5"]["models_dir"]) / f"{variant}_s{seed}.pt"


def batches(cfg: dict, split: str, mods=("image", "meteo"), filters: dict = None, batch_size: int = 256):
    ds = MultimodalDataset(cfg, split, modalities=mods, filters=filters)
    return ds, list(make_loader(ds, batch_size, False, 0))


@torch.no_grad()
def run_model(model, bs: list, transform=None, drop: tuple = ()) -> dict:
    """Probabilités (et logits, portes) sur une liste de batchs ; `transform(batch) -> batch` perturbe les entrées."""
    model.eval()
    ps, ls, gs = [], [], []
    for b in bs:
        if transform is not None:
            b = transform(b)
        inputs, mask = dict(b["inputs"]), dict(b["mask"])
        for m in drop:                                            # masque à 0 : le jeton appris remplace la modalité
            mask[m] = torch.zeros_like(mask[m])
        out = model(inputs, mask, b.get("lengths"))
        ls.append(out["logit"])
        ps.append(torch.sigmoid(out["logit"]))
        if out["gate"] is not None:
            gs.append(out["gate"].mean(1))
    return {"p": torch.cat(ps).numpy(), "logit": torch.cat(ls).numpy(),
            "gate": torch.cat(gs).numpy() if gs else None}


# ----------------------------------------------------------------------------- métriques
def auprc(y, p) -> float:
    return float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def full_metrics(y: np.ndarray, p: np.ndarray, thr: float, bins: int = 10) -> dict:
    yhat = (p >= thr).astype(int)
    pr, rc, f1, sup = precision_recall_fscore_support(y, yhat, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"auprc": auprc(y, p), "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
            "f1": float(f1[1]), "precision": float(pr[1]), "recall": float(rc[1]),
            "f1_non_stress": float(f1[0]), "precision_non_stress": float(pr[0]), "recall_non_stress": float(rc[0]),
            "balanced_acc": float((rc[0] + rc[1]) / 2), "ece": ece(y, p, bins), "brier": float(np.mean((p - y) ** 2)),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected Calibration Error (Guo et al., 2017), classes binaires : |fréquence observée − confiance| pondéré,
    sur des intervalles de probabilité de stress de même largeur."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            e += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return float(e)


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [{"bin": b, "conf": float(p[idx == b].mean()), "freq": float(y[idx == b].mean()), "n": int((idx == b).sum())}
            for b in range(bins) if (idx == b).any()]


def fit_temperature(logit: np.ndarray, y: np.ndarray) -> float:
    """Température T (logit / T) minimisant la log-vraisemblance sur la validation (calibration a posteriori)."""
    from scipy.optimize import minimize_scalar

    def nll(t):
        q = 1 / (1 + np.exp(-logit / t))
        q = np.clip(q, 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


# ----------------------------------------------------------------------------- incertitude et tests
def stratified_indices(y: np.ndarray, n_boot: int, seed: int = 0) -> list:
    """Indices bootstrap stratifiés : chaque rééchantillon garde le nombre de stress / non-stress du test."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)]


def bootstrap_ci(y: np.ndarray, probs: list, idx: list, alpha: float = 0.05, metric=auprc) -> dict:
    """IC à 95 % de la métrique MOYENNE sur les graines (`probs` : une liste de vecteurs de probabilités)."""
    point = float(np.mean([metric(y, p) for p in probs]))
    vals = np.array([np.mean([metric(y[i], p[i]) for p in probs]) for i in idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"mean": point, "lo": float(lo), "hi": float(hi)}


def paired_bootstrap_diff(y, probs_a: list, probs_b: list, idx: list, alpha: float = 0.05) -> dict:
    """IC de la différence d'AUC-PR (A − B) sur les mêmes rééchantillons ; p = part de signe opposé (×2)."""
    point = float(np.mean([auprc(y, p) for p in probs_a]) - np.mean([auprc(y, p) for p in probs_b]))
    d = np.array([np.mean([auprc(y[i], p[i]) for p in probs_a]) - np.mean([auprc(y[i], p[i]) for p in probs_b])
                  for i in idx])
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    p_two = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {"diff": point, "lo": float(lo), "hi": float(hi), "p_bootstrap": p_two}


def mcnemar(y: np.ndarray, yhat_a: np.ndarray, yhat_b: np.ndarray) -> dict:
    """Test de McNemar exact (binomial) sur les désaccords : b = A juste / B faux, c = A faux / B juste."""
    a_ok, b_ok = yhat_a == y, yhat_b == y
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c > 0 else 1.0
    return {"b_A_juste_B_faux": b, "c_A_faux_B_juste": c, "p_value": p}


def wilcoxon(a: list, b: list) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return {"n": len(d), "median_diff": 0.0, "statistic": float("nan"), "p_value": 1.0}
    r = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"n": len(d), "median_diff": float(np.median(d)), "statistic": float(r.statistic),
            "p_value": float(r.pvalue)}


def fmt_ms(m: float, s: float, nd: int = 3) -> str:
    return "—" if m is None or np.isnan(m) else f"{m:.{nd}f} ± {s:.{nd}f}"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
