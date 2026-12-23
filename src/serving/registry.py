"""T6 — Partie A : registre de modèles MLflow (enregistrement du paquet, chargement par alias).

- `register` : journalise le paquet d'inférence (run de l'expérience projet7-t6-serving), enregistre le modèle ONNX
  (saveur mlflow.onnx, donc aussi pyfunc) comme nouvelle version de `projet7-stress-hydrique`, lie la version à un
  commit Git et à une version des données (tags), puis pose l'alias demandé (champion ou challenger).
- `fetch` : ce qu'utilisent l'API et le monitoring. Résout l'alias -> version, télécharge le modèle depuis le registre
  (jamais un fichier copié à la main) et la référence de monitoring du même run.

Usage :
    python -m src.serving.registry register --package models/t6/package --alias champion [--if-empty]
    python -m src.serving.registry promote --version 3          # alias champion -> v3, ancien -> « precedent »
    python -m src.serving.registry show
Le registre est celui de MLFLOW_TRACKING_URI (serveur MLflow du docker compose), sinon params.yaml > mlflow.
"""
import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from src.common import get_logger, load_config

log = get_logger("serving.registry")


def tracking_uri(cfg: dict = None) -> str:
    return os.environ.get("MLFLOW_TRACKING_URI") or (cfg or {}).get("mlflow", {}).get("tracking_uri", "sqlite:///mlflow.db")


@dataclass
class Fetched:
    name: str
    version: str
    alias: str
    run_id: str
    model_dir: Path
    onnx_path: Path
    reference_path: Path
    created: int
    tags: dict


def register(package: Path, name: str, alias: str, experiment: str, uri: str, if_empty: bool = False,
             extra_tags: dict = None) -> dict:
    import mlflow
    import onnx
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    if if_empty:
        try:
            mv = client.get_model_version_by_alias(name, alias)
            log.info("Registre déjà initialisé : %s@%s = v%s (rien à faire)", name, alias, mv.version)
            return {"name": name, "version": mv.version, "alias": alias, "skipped": True}
        except Exception:  # noqa: BLE001 - alias ou modèle absent
            pass
    conf = json.loads((package / "serving_config.json").read_text(encoding="utf-8"))
    loc = os.environ.get("MLFLOW_ARTIFACT_LOCATION")              # registre temporaire (tests) : artefacts à part
    if loc and mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=loc)
    mlflow.set_experiment(experiment)
    tags = {"git_commit": conf["git_commit"], "dvc_lock_md5": conf["dvc_lock_md5"],
            "data_samples_md5": conf["data_version"].get("data/processed/samples", ""),
            "data_splits_md5": conf["data_version"].get("data/processed/splits", ""),
            "modele_fusion": f"{conf['champion']['variant']}_s{conf['champion']['seed']}",
            "origine": conf["champion"].get("origine", ""),
            "fallback": f"{conf['fallback']['variant']}_s{conf['fallback']['seed']}",
            "format": "onnx", "role": alias, **(extra_tags or {})}
    with mlflow.start_run(run_name=f"paquet_{alias}") as run:
        mlflow.set_tags(tags)
        mlflow.log_params({"threshold_policy": conf["threshold_policy"]["policy"],
                           "recall_target": conf["threshold_policy"]["recall_target"],
                           **{f"seuil_{r}": v["threshold"] for r, v in conf["routes"].items()},
                           **{f"temperature_{r}": v["temperature"] for r, v in conf["routes"].items()}})
        # métrique non définie (ex. aucun stress dans le test réduit de la CI) : non journalisée. MLflow écrit
        # une deuxième fois les métriques du run à log_model, et deux NaN identiques violent alors sa contrainte
        # d'unicité (IntegrityError).
        mlflow.log_metrics({f"{s}_{k}_{r}": v[s][k] for r, v in conf["routes"].items()
                            for s in ("val", "test") for k in ("auprc", "recall", "precision")
                            if v[s][k] is not None and math.isfinite(v[s][k])})
        mlflow.log_metric("non_regression_max_abs_diff", conf["non_regression"]["max_abs_diff"])
        mlflow.log_artifacts(str(package), "package")
        info = mlflow.onnx.log_model(onnx.load(str(package / "model.onnx")), name="model",
                                     registered_model_name=name, save_as_external_data=False,
                                     metadata={"serving": "projet7", "routes": list(conf["routes"])})
        version = str(info.registered_model_version)
        for k, v in tags.items():
            client.set_model_version_tag(name, version, k, str(v))
        client.update_model_version(name, version, description=(
            f"Paquet d'inférence ONNX ({alias}) : {tags['modele_fusion']} ({tags['origine']}) "
            f"+ repli {tags['fallback']}. "
            f"Commit {conf['git_commit'][:8]}, données {tags['data_samples_md5'][:8]}."))
    if alias == "champion":
        promote(name, version, uri, alias)                      # l'ancien champion garde l'alias « precedent »
    else:
        client.set_registered_model_alias(name, alias, version)
    log.info("Enregistré : %s v%s (alias %s), run %s", name, version, alias, run.info.run_id)
    return {"name": name, "version": version, "alias": alias, "run_id": run.info.run_id}


def promote(name: str, version: str, uri: str, alias: str = "champion", previous: str = "precedent") -> dict:
    """Alias `alias` -> `version` ; l'ancienne version garde l'alias `previous` (retour arrière possible)."""
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    old = None
    try:
        old = str(client.get_model_version_by_alias(name, alias).version)
    except Exception:  # noqa: BLE001
        pass
    if old and old != str(version):
        client.set_registered_model_alias(name, previous, old)
    client.set_registered_model_alias(name, alias, str(version))
    log.info("Promotion : %s@%s v%s -> v%s", name, alias, old, version)
    return {"name": name, "alias": alias, "from": old, "to": str(version)}


def resolve(name: str, alias: str, uri: str):
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(uri)
    return MlflowClient().get_model_version_by_alias(name, alias)


def fetch(name: str, alias: str, uri: str, dst: Path) -> Fetched:
    import mlflow
    mv = resolve(name, alias, uri)
    dst = Path(dst) / f"v{mv.version}"
    model_dir = Path(mlflow.artifacts.download_artifacts(f"models:/{name}/{mv.version}", dst_path=str(dst / "model")))
    ref = Path(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="package/reference.npz",
                                                    dst_path=str(dst / "ref")))
    onnx_path = next(model_dir.rglob("*.onnx"))
    return Fetched(name, str(mv.version), alias, mv.run_id, model_dir, onnx_path, ref,
                   int(mv.creation_timestamp or 0), dict(mv.tags or {}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["register", "promote", "show"])
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--package", default=None)
    ap.add_argument("--alias", default=None)
    ap.add_argument("--version", default=None)
    ap.add_argument("--if-empty", action="store_true")
    ap.add_argument("--out", default=None, help="écrit aussi le résultat (JSON) dans ce fichier")
    a = ap.parse_args()
    cfg = load_config(a.config)
    T6, uri = cfg["t6"], tracking_uri(cfg)
    if a.action == "register":
        out = register(Path(a.package or T6["package_dir"]), T6["registry_name"], a.alias or T6["alias"],
                       T6["experiment"], uri, a.if_empty)
    elif a.action == "promote":
        out = promote(T6["registry_name"], a.version, uri, T6["alias"])
    else:
        mv = resolve(T6["registry_name"], a.alias or T6["alias"], uri)
        out = {"name": mv.name, "version": mv.version, "run_id": mv.run_id, "tags": dict(mv.tags or {})}
    text = json.dumps(out, indent=2, ensure_ascii=False, default=str)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
