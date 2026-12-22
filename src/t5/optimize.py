"""T5, partie B : optimisation des hyperparamètres d'une variante avec Optuna (TPE + élagage par la médiane).

- Budget fixe et identique pour toutes les variantes (t5.hpo.n_trials), déclaré dans params.yaml.
- Objectif : AUC-PR de VALIDATION (saison 2023-24) au meilleur point de contrôle ; le test n'est jamais lu.
- Chaque essai = un run MLflow imbriqué sous le run parent « hpo_<variante> » (expérience projet7-t5-hpo).
- Sorties (reports/t5/hpo/) : <variante>_best.json (meilleurs paramètres), <variante>_trials.csv (historique),
  <variante>_importance.json, figures (historique, importance, sensibilité).

Usage :
    python -m src.t5.optimize --config configs/params.yaml --variant gmu
"""
import argparse
import copy
import time

import optuna
import pandas as pd

from src.common import get_logger, load_config
from src.t5.common import out_dir, set_path, write_json
from src.train import file_md5, fit, git_info

log = get_logger("optimize")


def suggest(trial: optuna.Trial, space: dict, variant: str) -> dict:
    """Tire une configuration dans l'espace déclaré (paramètres restreints à certaines variantes / conditionnels)."""
    chosen = {}
    for path, sp in space.items():
        if "variants" in sp and variant not in sp["variants"]:
            continue
        if any(chosen.get(k) != v for k, v in sp.get("when", {}).items()):
            continue
        if sp["type"] == "float":
            chosen[path] = trial.suggest_float(path, sp["low"], sp["high"], log=sp.get("log", False))
        elif sp["type"] == "int":
            chosen[path] = trial.suggest_int(path, sp["low"], sp["high"], log=sp.get("log", False))
        else:
            chosen[path] = trial.suggest_categorical(path, sp["choices"])
    return chosen


def trial_cfg(cfg: dict, params: dict) -> dict:
    H = cfg["t5"]["hpo"]
    c = copy.deepcopy(cfg)
    for k, v in params.items():
        set_path(c, k, v)
    c["train"]["epochs"], c["train"]["early_stopping_patience"] = H["max_epochs"], H["early_stopping_patience"]
    return c


def main(config_path: str, variant: str) -> None:
    import mlflow
    cfg = load_config(config_path)
    H = cfg["t5"]["hpo"]
    out = out_dir(cfg, "hpo")
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["t5"]["experiments"]["hpo"])
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, H["space"], variant)
        r = fit(trial_cfg(cfg, params), variant, H["seed"], spec={
            "name": f"{variant}_essai{trial.number:03d}", "nested": True, "save_model": False,
            "runs_dir": str(out / "trials"), "log_artifacts": False,
            "tags": {"stage": "hpo", "optuna_trial": str(trial.number)}}, trial=trial)
        trial.set_user_attr("best_epoch", r["best_epoch"])
        trial.set_user_attr("epoch_time_s", r["epoch_time_s"])
        return r["val_auprc"]

    t0 = time.time()
    with mlflow.start_run(run_name=f"hpo_{variant}"):
        mlflow.set_tags({"stage": "hpo", "variant": variant, "author": cfg["mlflow"]["author"], **git_info(),
                         "dvc_lock_md5": file_md5("dvc.lock")})
        mlflow.log_params({"variant": variant, "n_trials": H["n_trials"], "sampler": "TPE",
                           "pruner": "MedianPruner", "seed": H["seed"], "max_epochs": H["max_epochs"],
                           "objective": "val_auprc"})
        study = optuna.create_study(
            study_name=f"hpo_{variant}", direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=H["seed"]),
            pruner=optuna.pruners.MedianPruner(**H["pruner"]))
        study.optimize(objective, n_trials=H["n_trials"], catch=())
        df = study.trials_dataframe()
        df.to_csv(out / f"{variant}_trials.csv", index=False)
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        best = study.best_trial
        try:
            imp = {k: float(v) for k, v in optuna.importance.get_param_importances(study, normalize=True).items()}
        except Exception as e:  # pragma: no cover - trop peu d'essais (CI)
            log.warning("importance non calculée : %s", e)
            imp = {}
        res = {"variant": variant, "best_value": float(best.value), "best_trial": best.number,
               "params": best.params, "best_epoch": best.user_attrs.get("best_epoch"),
               "n_trials": len(study.trials), "n_complete": len(done), "n_pruned": len(pruned),
               "duration_s": round(time.time() - t0, 1), "importance": imp}
        write_json(out / f"{variant}_best.json", res)
        write_json(out / f"{variant}_importance.json", imp)
        figs = _plots(study, df, imp, variant, out)
        mlflow.log_metrics({"best_val_auprc": res["best_value"], "n_complete": len(done), "n_pruned": len(pruned)})
        mlflow.log_dict(res, "hpo/best.json")
        mlflow.log_artifact(str(out / f"{variant}_trials.csv"), "hpo")
        for f in figs:
            mlflow.log_artifact(str(f), "hpo")
    log.info("%s : meilleur essai %d, AUC-PR val %.4f, %d terminés / %d élagués, %.0f s",
             variant, best.number, best.value, len(done), len(pruned), time.time() - t0)


def _plots(study, df: pd.DataFrame, imp: dict, variant: str, out) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    fig, ax = plt.subplots(figsize=(6, 3.2))
    comp = df[df.state == "COMPLETE"]
    ax.scatter(comp.number, comp.value, s=18, label="essai terminé")
    pr = df[df.state == "PRUNED"]
    if len(pr):
        ax.scatter(pr.number, pr.value.fillna(0), s=18, marker="x", color="grey", label="essai élagué")
    ax.plot(comp.number, comp.value.cummax(), color="tab:red", label="meilleur jusqu'ici")
    ax.set(xlabel="essai", ylabel="AUC-PR validation", title=f"Historique Optuna — {variant}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    files.append(out / f"{variant}_history.png")
    fig.savefig(files[-1], dpi=120)
    plt.close(fig)
    if imp:
        fig, ax = plt.subplots(figsize=(6, 0.35 * len(imp) + 1))
        ks = list(imp)[::-1]
        ax.barh(ks, [imp[k] for k in ks], color="tab:blue")
        ax.set(xlabel="importance (fANOVA, normalisée)", title=f"Importance des hyperparamètres — {variant}")
        fig.tight_layout()
        files.append(out / f"{variant}_importance.png")
        fig.savefig(files[-1], dpi=120)
        plt.close(fig)
        top = [k for k in imp][:2]
        fig, axes = plt.subplots(1, len(top), figsize=(4.2 * len(top), 3.2), squeeze=False)
        for ax, k in zip(axes[0], top):
            col = f"params_{k}"
            d = comp[[col, "value"]].dropna()
            x = d[col]
            if x.dtype == object:
                cats = sorted(x.unique(), key=str)
                ax.scatter([cats.index(v) for v in x], d.value, s=18)
                ax.set_xticks(range(len(cats)), [str(c) for c in cats])
            else:
                ax.scatter(x, d.value, s=18)
                if k in ("train.lr", "train.lr_enc", "train.weight_decay"):
                    ax.set_xscale("log")
                if k in study.best_params:
                    ax.axvline(study.best_params[k], color="tab:red", ls="--", lw=1)
            ax.set(xlabel=k, ylabel="AUC-PR validation")
        fig.suptitle(f"Sensibilité (essais Optuna) — {variant}")
        fig.tight_layout()
        files.append(out / f"{variant}_slices.png")
        fig.savefig(files[-1], dpi=120)
        plt.close(fig)
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--variant", required=True)
    a = ap.parse_args()
    main(a.config, a.variant)
