"""Entraînement d'une variante de modèle pour une graine, tracé dans MLflow.

- Données : splits train / val du pipeline (aucun nouveau découpage), normalisation du train.
- Reproductibilité : graines Python / NumPy / PyTorch, torch.use_deterministic_algorithms(True), CPU,
  DataLoader sans worker avec générateur seedé, nombre de threads fixé.
- Sélection sur la VALIDATION uniquement : early stopping sur l'AUC-PR de validation, meilleur point de
  contrôle sauvegardé, seuil de décision choisi sur la validation (F1 maximal). Le test n'est pas lu ici.
- Optimisation : AdamW, ReduceLROnPlateau, écrêtage des gradients, perte pondérée (N_neg / N_pos du train).
- MLflow : paramètres complets, tags (type de modèle, auteur, commit Git, empreintes DVC), courbes par
  époque (pertes, AUC-PR, temps, mémoire), artefacts (point de contrôle, config, courbes).

Usage :
    python -m src.train --config configs/params.yaml --variant gmu --seed 42
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.common import get_logger, load_config
from src.data.dataset import MultimodalDataset, collate
from src.models.multimodal import MultimodalModel, compute_loss

log = get_logger("train")


# ----------------------------------------------------------------------------- utilitaires
def set_seed(seed: int, threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)
    os.environ["PYTHONHASHSEED"] = str(seed)


def make_loader(ds, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=0, generator=g)


def in_dims(cfg: dict) -> dict:
    """Dimensions d'entrée lues dans norm_stats.json : canaux image (+ 1 pour le masque), variables météo."""
    st = json.loads((Path(cfg["paths"]["splits_dir"]) / "norm_stats.json").read_text(encoding="utf-8"))
    return {"image": len(st["image"]["channels"]) + 1, "meteo": len(st["meteo"]["features"])}


@torch.no_grad()
def predict(model, loader, drop: tuple = ()) -> tuple:
    """Probabilités, labels et portes moyennes ; `drop` masque des modalités (absentes à l'inférence)."""
    model.eval()
    ps, ys, gates = [], [], []
    for b in loader:
        inputs, mask = dict(b["inputs"]), dict(b["mask"])
        for m in drop:
            inputs[m], mask[m] = None, torch.zeros_like(mask[m])
        out = model(inputs, mask, b.get("lengths"))
        ps.append(torch.sigmoid(out["logit"]))
        ys.append(b["y"])
        if out["gate"] is not None:
            gates.append(out["gate"].mean(1))
    return torch.cat(ps).numpy(), torch.cat(ys).numpy(), (torch.cat(gates).numpy() if gates else None)


def scores(p: np.ndarray, y: np.ndarray, thr: float = 0.5) -> dict:
    two = len(np.unique(y)) == 2
    yhat = (p >= thr).astype(int)
    return {"auprc": float(average_precision_score(y, p)) if two else float("nan"),
            "roc_auc": float(roc_auc_score(y, p)) if two else float("nan"),
            "f1": float(f1_score(y, yhat, zero_division=0)),
            "recall": float(yhat[y == 1].mean()) if (y == 1).any() else float("nan"),
            "balanced_acc": float((yhat[y == 1].mean() + (1 - yhat[y == 0]).mean()) / 2) if two else float("nan")}


def best_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """Seuil qui maximise le F1 sur la validation (0,5 si une seule classe)."""
    if len(np.unique(y)) < 2:
        return 0.5
    cands = np.unique(np.round(p, 4))
    f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in cands]
    return float(cands[int(np.argmax(f1s))])


def file_md5(path: str) -> str:
    try:
        return hashlib.md5(Path(path).read_bytes()).hexdigest()
    except OSError:
        return "absent"


def git_info() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "inconnu"
    return {"git_commit": run("rev-parse", "HEAD"), "git_dirty": str(bool(run("status", "--porcelain", "--", "src")))}


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        out.update(flatten(v, key + ".") if isinstance(v, dict) else {key: v})
    return out


# ----------------------------------------------------------------------------- entraînement
def fit(cfg: dict, variant: str, seed: int, use_mlflow: bool = True) -> dict:
    T, M = cfg["train"], cfg["model"]
    set_seed(seed, T.get("num_threads", 4))
    mods = M["variants"][variant]["modalities"]
    ds_tr = MultimodalDataset(cfg, "train", train=True, seed=seed, modalities=mods)
    ds_va = MultimodalDataset(cfg, "val", train=False, modalities=mods)
    tr = make_loader(ds_tr, T["batch_size"], True, seed)
    va = make_loader(ds_va, 256, False, seed)
    y_tr = ds_tr.items["label"].to_numpy()
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    dims = in_dims(cfg)
    model = MultimodalModel(M, variant, dims)
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", **T["lr_scheduler"])
    run_name = f"{variant}_s{seed}"
    log.info("%s : %d paramètres, %d train / %d val, pos_weight = %.2f",
             run_name, model.n_parameters(), len(ds_tr), len(ds_va), pos_weight)

    mlf = None
    if use_mlflow:
        import mlflow
        mlf = mlflow
        mlf.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlf.set_experiment(cfg["mlflow"]["experiment"])
        mlf.start_run(run_name=run_name)
        mlf.set_tags({"model_type": M["variants"][variant]["tag"], "variant": variant,
                      "author": cfg["mlflow"]["author"],
                      **git_info(), "dvc_lock_md5": file_md5("dvc.lock"),
                      "data_splits_md5": file_md5(Path(cfg["paths"]["splits_dir"]) / "train.csv")})
        mlf.log_params({"variant": variant, "seed": seed, "pos_weight": round(pos_weight, 4),
                        "n_parameters": model.n_parameters(), **flatten(M["variants"][variant], "variant."),
                        **flatten({k: v for k, v in M.items() if k != "variants"}, "model."),
                        **flatten(T, "train."), **flatten(cfg.get("augment", {}), "augment.")})

    best, best_state, wait, history = -1.0, None, 0, []
    proc = psutil.Process()
    for epoch in range(1, T["epochs"] + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for b in tr:
            out = model(b["inputs"], b["mask"], b.get("lengths"))
            loss = compute_loss(out, b["y"], pos_weight, M.get("aux_loss_weight", 0.0))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"])
            opt.step()
            tot, n = tot + loss.item() * len(b["y"]), n + len(b["y"])
        p_va, y_va, _ = predict(model, va)
        with torch.no_grad():
            val_loss = float(torch.nn.functional.binary_cross_entropy(
                torch.tensor(p_va).clamp(1e-6, 1 - 1e-6), torch.tensor(y_va),
                weight=torch.where(torch.tensor(y_va) == 1, pos_weight, 1.0)))
        s = scores(p_va, y_va)
        sel = s["auprc"] if not np.isnan(s["auprc"]) else -val_loss
        sched.step(sel)
        row = {"epoch": epoch, "train_loss": tot / n, "val_loss": val_loss, "val_auprc": s["auprc"],
               "val_roc_auc": s["roc_auc"], "lr": opt.param_groups[0]["lr"], "epoch_time_s": time.time() - t0,
               "memory_mb": proc.memory_info().rss / 2 ** 20}
        history.append(row)
        if mlf:
            mlf.log_metrics({k: v for k, v in row.items() if k != "epoch" and not np.isnan(v)}, step=epoch)
        log.info("%s ép. %02d | perte train %.4f | perte val %.4f | AUC-PR val %.4f | %.1f s | %.0f Mo",
                 run_name, epoch, row["train_loss"], val_loss, s["auprc"], row["epoch_time_s"], row["memory_mb"])
        if sel > best + 1e-4:
            best, wait, best_epoch = sel, 0, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= T["early_stopping_patience"]:
                log.info("%s : arrêt anticipé à l'époque %d (meilleure : %d)", run_name, epoch, best_epoch)
                break

    model.load_state_dict(best_state)
    p_va, y_va, g_va = predict(model, va)
    thr = best_threshold(p_va, y_va)
    val = scores(p_va, y_va, thr)
    result = {"variant": variant, "seed": seed, "best_epoch": best_epoch, "epochs_run": len(history),
              "threshold": thr, "n_parameters": model.n_parameters(),
              "epoch_time_s": float(np.mean([h["epoch_time_s"] for h in history])),
              "memory_mb": float(max(h["memory_mb"] for h in history)),
              **{f"val_{k}": v for k, v in val.items()},
              "val_gate_mean": None if g_va is None else float(g_va.mean()), "history": history}

    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt = models_dir / f"{run_name}.pt"
    runs_dir = Path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    if mlf:
        result["mlflow_run_id"] = mlf.active_run().info.run_id
        mlf.log_metrics({f"best_{k}": v for k, v in result.items()
                         if k.startswith("val_") and isinstance(v, float) and not np.isnan(v)})
        mlf.log_metric("threshold", thr)
    torch.save({"state_dict": model.state_dict(), "variant": variant, "seed": seed, "in_dims": dims,
                "threshold": thr, "model_cfg": M, "mlflow_run_id": result.get("mlflow_run_id")}, ckpt)
    (runs_dir / f"{run_name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if mlf:
        _log_curves(mlf, history, run_name, runs_dir)
        mlf.log_artifact(str(ckpt), "model")
        mlf.log_artifact("configs/params.yaml", "config")
        mlf.end_run()
    log.info("%s : meilleure époque %d, AUC-PR val %.4f, seuil %.3f -> %s",
             run_name, best_epoch, val["auprc"], thr, ckpt)
    return result


def _log_curves(mlf, history: list, run_name: str, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].set(title="Perte", xlabel="époque")
    ax[0].legend()
    ax[1].plot(ep, [h["val_auprc"] for h in history], color="tab:green")
    ax[1].set(title="AUC-PR validation", xlabel="époque")
    fig.suptitle(run_name)
    fig.tight_layout()
    path = out_dir / f"{run_name}_curves.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    mlf.log_artifact(str(path), "plots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--no-mlflow", action="store_true")
    a = parser.parse_args()
    fit(load_config(a.config), a.variant, a.seed, use_mlflow=not a.no_mlflow)
