"""T5 : entraînements à partir des meilleurs hyperparamètres (Optuna).

Sous-commandes :
  final        meilleure configuration d'une variante, une graine (modèle final candidat) -> models/t5/
  cv           validation croisée groupée par saison (leave-one-season-out) sur les saisons de développement,
               toutes les variantes, pour un pli -> reports/t5/cv/<pli>.json
  ablation     une configuration d'ablation (un composant changé) × graines -> reports/t5/ablation/<nom>.json
  shift        décalage géographique : entraînement sur une région, test sur l'autre -> reports/t5/shift/
  sensitivity  ré-entraînements en faisant varier l'hyperparamètre le plus influent -> reports/t5/sensitivity/

Dans les plis (cv, shift), les fusions qui utilisent des encodeurs pré-entraînés reprennent les modèles
unimodaux entraînés DANS LE MÊME PLI (aucune donnée du pli évalué n'est vue).

Usage :
    python -m src.t5.experiments final --variant gmu --seed 42
    python -m src.t5.experiments cv --fold 2022-2023
    python -m src.t5.experiments ablation --name sans_pertes_aux
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.common import get_logger, load_config
from src.t5.common import (
    VARIANTS,
    apply_overrides,
    auprc,
    batches,
    best_params,
    get_path,
    load_model,
    out_dir,
    run_model,
    tuned_cfg,
    write_json,
)
from src.train import fit

log = get_logger("t5")


def _final_spec(cfg: dict, exp: str, name: str, **kw) -> dict:
    return {"name": name, "experiment": cfg["t5"]["experiments"][exp], "tags": {"stage": exp}, **kw}


# ----------------------------------------------------------------------------- final
def final(cfg: dict, variant: str, seed: int) -> dict:
    c = tuned_cfg(cfg, variant)
    r = fit(c, variant, seed, spec=_final_spec(cfg, "final", f"{variant}_s{seed}",
                                                models_dir=cfg["t5"]["models_dir"],
                                                runs_dir=str(out_dir(cfg, "runs"))))
    return r


def final_epochs(cfg: dict, variant: str) -> int:
    """Nombre d'époques fixe des plis = médiane des meilleures époques des runs finaux (choisie sur la validation)."""
    eps = [json.loads((Path(cfg["t5"]["out_dir"]) / "runs" / f"{variant}_s{s}.json").read_text())["best_epoch"]
           for s in cfg["t5"]["seeds"]]
    return max(1, int(np.median(eps)))


# ----------------------------------------------------------------------------- plis (cv, shift)
def _fold_runs(cfg, variants, seeds, train_split, train_filter, eval_sets: dict, tag: str, exp: str,
               val_split=None, val_filter=None) -> list:
    """Entraîne chaque variante × graine dans un pli, unimodales d'abord (encodeurs réutilisés par les fusions)."""
    models_dir = Path(cfg["t5"]["models_dir"]).parent / "t5_plis" / exp / tag      # hors de models/t5 (DVC)
    rows = []
    order = [v for v in VARIANTS if v in variants and v in ("image_only", "meteo_only")] + \
            [v for v in VARIANTS if v in variants and v not in ("image_only", "meteo_only")]
    for v in order:
        c = tuned_cfg(cfg, v)
        c["t5"]["pretrained"] = str(models_dir / ("{variant}_" + tag + "_s{seed}.pt"))
        if get_path(c, "train.encoder_init") == "pretrained" and not all(u in variants for u in ("image_only",
                                                                                                "meteo_only")):
            c["train"]["encoder_init"] = "scratch"
        mods = c["model"]["variants"][v]["modalities"]
        evals = {k: batches(c, split, mods, flt) for k, (split, flt) in eval_sets.items()}
        for s in seeds:
            spec = _final_spec(cfg, exp, f"{v}_{tag}_s{s}", models_dir=str(models_dir),
                               runs_dir=str(out_dir(cfg, exp, "runs")), train_split=train_split,
                               train_filter=train_filter, val_split=val_split, val_filter=val_filter,
                               fixed_epochs=None if val_split else final_epochs(cfg, v),
                               save_model=v in ("image_only", "meteo_only"), log_artifacts=False)
            spec["tags"] = {"stage": exp, "fold": tag}
            r = fit(c, v, s, spec=spec)
            row = {"variant": v, "seed": s, "fold": tag, "epochs": r["epochs_run"]}
            for k, (ds, bs) in evals.items():
                y = ds.items["label"].to_numpy()
                if len(y) == 0:      # ex. jeu réduit de la CI : aucune image de cette région dans la saison de test
                    row[f"{k}_auprc"] = row[f"{k}_prevalence"] = row[f"{k}_roc_auc"] = float("nan")
                    row[f"{k}_n"] = 0
                    continue
                p = run_model(r["model"], bs)["p"]
                row[f"{k}_auprc"], row[f"{k}_prevalence"], row[f"{k}_n"] = auprc(y, p), float(y.mean()), len(y)
                row[f"{k}_roc_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
            rows.append(row)
            log.info("%s : %s", r["name"], {k: round(v, 3) for k, v in row.items() if k.endswith("auprc")})
    return rows


def cv(cfg: dict, fold: str) -> None:
    C = cfg["t5"]["cv"]
    rest = [s for s in C["seasons"] if s != fold]
    rows = _fold_runs(cfg, VARIANTS, C["seeds"], ["train", "val"], {"season": rest},
                      {"fold": (["train", "val"], {"season": [fold]})}, tag=fold, exp="cv")
    write_json(out_dir(cfg, "cv") / f"{fold}.json", rows)


def shift(cfg: dict, source: str) -> None:
    """Entraîné / validé sur la région `source`, évalué sur le test des deux régions (même saison 2024-25)."""
    S = cfg["t5"]["shift"]
    target = {"beja": "jendouba", "jendouba": "beja"}[source]
    rows = _fold_runs(cfg, S["variants"], S["seeds"], "train", {"region": [source]},
                      {"source": ("test", {"region": [source]}), "cible": ("test", {"region": [target]})},
                      tag=f"de_{source}", exp="shift", val_split="val", val_filter={"region": [source]})
    write_json(out_dir(cfg, "shift") / f"de_{source}.json", rows)


# ----------------------------------------------------------------------------- ablations
def ablation(cfg: dict, name: str) -> None:
    A = cfg["t5"]["ablation"]
    ref = A["reference"]
    over = A["configs"][name]
    base = tuned_cfg(cfg, ref)
    c, v = apply_overrides(base, ref, over)
    same_as_ref = c == base and v == ref
    val_bs = {}
    rows = []
    for s in A["seeds"]:
        if same_as_ref:                                           # modèle complet = runs finaux (déterministes)
            model, ck = load_model(Path(cfg["t5"]["models_dir"]) / f"{ref}_s{s}.pt")
            r = json.loads((Path(cfg["t5"]["out_dir"]) / "runs" / f"{ref}_s{s}.json").read_text())
            n_params = r["n_parameters"]
        else:
            r = fit(c, v, s, spec=_final_spec(cfg, "ablation", f"{name}_s{s}", save_model=False,
                                              runs_dir=str(out_dir(cfg, "ablation", "runs")), log_artifacts=False))
            model, n_params = r["model"], r["n_parameters"]
        mods = c["model"]["variants"][v]["modalities"]
        for split in ("val", "test"):
            if split not in val_bs:
                val_bs[split] = batches(c, split, mods)
            ds, bs = val_bs[split]
            row_p = run_model(model, bs)["p"]
            rows.append({"config": name, "seed": s, "split": split, "auprc": auprc(ds.items["label"].to_numpy(), row_p),
                         "n_parameters": n_params})
    write_json(out_dir(cfg, "ablation") / f"{name}.json", {"config": name, "overrides": over, "variant": v,
                                                           "reused_final": same_as_ref, "rows": rows})
    log.info("ablation %s : %s", name, {sp: round(np.mean([r["auprc"] for r in rows if r["split"] == sp]), 3)
                                       for sp in ("val", "test")})


# ----------------------------------------------------------------------------- sensibilité
def sensitivity(cfg: dict) -> None:
    """Fait varier l'hyperparamètre le plus influent (importance Optuna) autour de l'optimum, autres fixés."""
    S = cfg["t5"]["hpo"]["sensitivity"]
    v = S["variant"]
    imp = json.loads((Path(cfg["t5"]["out_dir"]) / "hpo" / f"{v}_best.json").read_text())["importance"]
    space = cfg["t5"]["hpo"]["space"]
    key = next((k for k in imp if space[k]["type"] in ("float", "int") or len(space[k]["choices"]) > 1), None)
    if key is None:
        return
    sp = space[key]
    if sp["type"] == "categorical":
        values = sp["choices"]
    elif sp.get("log"):
        values = list(np.geomspace(sp["low"], sp["high"], S["n_values"]))
    else:
        values = list(np.linspace(sp["low"], sp["high"], S["n_values"]))
    best = best_params(cfg, v)
    rows = []
    for val in values:
        c, vv = apply_overrides(tuned_cfg(cfg, v), v, {key: val.item() if hasattr(val, "item") else val})
        for s in S["seeds"]:
            r = fit(c, vv, s, spec=_final_spec(cfg, "hpo", f"sensib_{v}_{key}={val}_s{s}", save_model=False,
                                               runs_dir=str(out_dir(cfg, "sensitivity", "runs")),
                                               log_artifacts=False))
            rows.append({"param": key, "value": val, "seed": s, "val_auprc": r["val_auprc"]})
    write_json(out_dir(cfg, "sensitivity") / f"{v}.json", {"param": key, "best": best.get(key), "rows": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["final", "cv", "ablation", "shift", "sensitivity"])
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--variant")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--fold")
    ap.add_argument("--name")
    ap.add_argument("--source")
    a = ap.parse_args()
    cfg_ = load_config(a.config)
    {"final": lambda: final(cfg_, a.variant, a.seed), "cv": lambda: cv(cfg_, a.fold),
     "ablation": lambda: ablation(cfg_, a.name), "shift": lambda: shift(cfg_, a.source),
     "sensitivity": lambda: sensitivity(cfg_)}[a.command]()
