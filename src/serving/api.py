"""T6 — Partie B : API d'inférence multimodale (FastAPI).

  POST /predict      patch Sentinel-2 (.npz) et/ou série météo (.csv), l'une pouvant manquer -> prédiction
  POST /explain      prédiction + contribution des modalités (Shapley) + explications intra-modalité (bonus)
  POST /feedback     étiquette observée a posteriori (performance réelle, monitoring)
  GET  /health       état du service et du modèle chargé
  GET  /model-info   version, dates, commit, données, métriques de référence, lien vers la model card
  GET  /model-card   fiche du modèle (Markdown)
  GET  /metrics      métriques techniques au format Prometheus
  POST /admin/reload recharge l'alias du registre (sinon vérifié toutes les `reload_interval_s` secondes)

Le modèle est TOUJOURS chargé depuis le registre MLflow (alias `champion`), jamais depuis un fichier local.
Configuration par variables d'environnement : MLFLOW_TRACKING_URI, MODEL_NAME, MODEL_ALIAS, CONFIG_PATH,
PREDICTION_LOG, MODEL_CACHE_DIR, RELOAD_INTERVAL_S, LOAD_RETRIES.

Lancement local : uvicorn src.serving.api:app --port 8000
"""
import datetime as dt
import io
import os
import threading
import time
import uuid
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import TypeAdapter, ValidationError

from src.common import get_logger, load_config
from src.serving import observability as obs
from src.serving.features import InputError
from src.serving.model import ServingModel
from src.serving.registry import fetch, resolve, tracking_uri
from src.serving.schemas import (
    ExplainResponse,
    Feedback,
    HealthResponse,
    ImagePatch,
    ModelInfo,
    PredictResponse,
    meteo_day_model,
)

log = get_logger("serving.api")
REPO_CARD = "https://github.com/medali-chihi/deep_learning/blob/main/reports/t6/package/MODEL_CARD.md"


class Settings:
    def __init__(self):
        self.config_path = os.environ.get("CONFIG_PATH", "configs/params.yaml")
        cfg = load_config(self.config_path)
        T6 = cfg["t6"]
        self.api = T6["api"]
        self.uri = tracking_uri(cfg)
        self.name = os.environ.get("MODEL_NAME", T6["registry_name"])
        self.alias = os.environ.get("MODEL_ALIAS", T6["alias"])
        self.cache = Path(os.environ.get("MODEL_CACHE_DIR", ".cache/models"))
        self.log_path = os.environ.get("PREDICTION_LOG", self.api["log_path"])
        self.reload_s = float(os.environ.get("RELOAD_INTERVAL_S", self.api["reload_interval_s"]))
        self.retries = int(os.environ.get("LOAD_RETRIES", 30))


class State:
    def __init__(self, s: Settings):
        self.s = s
        self.model: Optional[ServingModel] = None
        self.fetched = None
        self.card = ""
        self.error: Optional[str] = None
        self.started = time.time()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.plog = obs.PredictionLog(s.log_path, s.api["retention_days"])
        self.MeteoDay = None

    def load(self) -> bool:
        """Résout l'alias ; télécharge et charge la version si elle a changé. Renvoie True si changement."""
        mv = resolve(self.s.name, self.s.alias, self.s.uri)
        if self.model is not None and str(mv.version) == self.model.version:
            return False
        f = fetch(self.s.name, self.s.alias, self.s.uri, self.s.cache)
        m = ServingModel(f.onnx_path, version=f.version, name=f.name)
        card = ""
        try:
            import mlflow
            p = mlflow.artifacts.download_artifacts(run_id=f.run_id, artifact_path="package/MODEL_CARD.md",
                                                    dst_path=str(Path(self.s.cache) / f"v{f.version}" / "card"))
            card = Path(p).read_text(encoding="utf-8")
        except Exception:  # noqa: BLE001 - fiche absente : non bloquant
            pass
        P = m.conf["preprocessing"]
        meteo_day = meteo_day_model(m.conf["inputs"]["meteo_features"], self.s.api["meteo_bounds"],
                                    float(P["meteo"]["fill_value"]))
        with self.lock:
            old = self.model.version if self.model else None
            self.model, self.fetched, self.card, self.error = m, f, card, None
            self.MeteoDay = TypeAdapter(List[meteo_day])
        obs.MODEL_INFO.clear()
        obs.MODEL_INFO.labels(f.name, f.version).set(1)
        obs.MODEL_LOADED_AT.set(time.time())
        if old is not None:
            obs.RELOADS.inc()
        log.info("Modèle chargé depuis le registre : %s (alias %s, run %s)", m.label, self.s.alias, f.run_id)
        return True

    def load_with_retries(self) -> None:
        for i in range(self.s.retries):
            try:
                self.load()
                return
            except Exception as e:  # noqa: BLE001 - registre pas encore prêt
                self.error = f"{type(e).__name__}: {e}"
                log.warning("Chargement du modèle impossible (essai %d/%d) : %s", i + 1, self.s.retries, self.error)
                if self.stop.wait(2):
                    return

    def watch(self) -> None:
        """Vérifie l'alias du registre (promotion) et purge le journal une fois par jour (conservation limitée)."""
        last_purge = time.time()
        while not self.stop.wait(self.s.reload_s):
            try:
                self.load()
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"
            if time.time() - last_purge > 86400:
                last_purge = time.time()
                self.plog.purge()


def create_app(settings: Settings = None) -> FastAPI:
    s = settings or Settings()
    st = State(s)

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app):
        n = st.plog.purge()
        if n:
            log.info("Journal : %d ligne(s) au-delà de %d jours supprimée(s)", n, s.api["retention_days"])
        st.load_with_retries()
        th = threading.Thread(target=st.watch, daemon=True)
        th.start()
        yield
        st.stop.set()

    app = FastAPI(title="Projet 7 — stress hydrique du blé (Sentinel-2 + météo)", version="1.0", lifespan=lifespan,
                  description="API d'inférence multimodale. Une modalité peut manquer : voir le champ `mode`.")
    app.state.st = st

    @app.middleware("http")
    async def metrics_mw(request: Request, call_next):
        t = time.perf_counter()
        try:
            resp = await call_next(request)
            status = resp.status_code
        except Exception:
            status = 500
            raise
        finally:
            route = request.scope.get("route")
            ep = getattr(route, "path", "autre")
            obs.REQUESTS.labels(ep, request.method, str(status)).inc()
            obs.LATENCY.labels(ep).observe(time.perf_counter() - t)
        return resp

    def model_or_503() -> ServingModel:
        if st.model is None:
            raise HTTPException(503, {"erreur": "modèle non chargé", "cause": st.error})
        return st.model

    # ------------------------------------------------------------------------------------ lecture des entrées
    async def read_upload(up: Optional[UploadFile], field: str, exts: tuple, max_bytes: int) -> Optional[bytes]:
        if up is None or not up.filename:
            return None
        if not up.filename.lower().endswith(exts):
            raise HTTPException(422, {"champ": field, "erreur": f"format accepté : {' ou '.join(exts)} "
                                                                f"(reçu : {up.filename})"})
        data = await up.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, {"champ": field, "erreur": f"fichier trop volumineux (max {max_bytes} octets)"})
        if not data:
            raise HTTPException(422, {"champ": field, "erreur": "fichier vide"})
        return data

    def parse_image(data: bytes, m: ServingModel) -> ImagePatch:
        try:
            z = np.load(io.BytesIO(data), allow_pickle=False)
            keys = set(z.files)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, {"champ": "image", "erreur": f".npz illisible : {e}"}) from e
        missing = {"bands", "scl", "band_names"} - keys
        if missing:
            raise HTTPException(422, {"champ": "image", "erreur": f"clés manquantes dans le .npz : {sorted(missing)}"})
        try:
            return ImagePatch(bands=z["bands"], scl=z["scl"], band_names=[str(b) for b in z["band_names"]],
                              date=str(z["date"]) if "date" in keys else None,
                              expected_bands=list(m.conf["preprocessing"]["sentinel2"]["bands"]),
                              size=int(m.image_shape[-1]))
        except ValidationError as e:
            raise HTTPException(422, {"champ": "image", "erreur": _msgs(e)}) from e

    def parse_meteo(data: bytes, m: ServingModel) -> pd.DataFrame:
        feats = m.conf["inputs"]["meteo_features"]
        try:
            df = pd.read_csv(io.BytesIO(data))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, {"champ": "meteo", "erreur": f"CSV illisible : {e}"}) from e
        missing = [c for c in ["date"] + feats if c not in df.columns]
        if missing:
            raise HTTPException(422, {"champ": "meteo", "erreur": f"colonnes manquantes : {missing}",
                                      "colonnes_attendues": ["date"] + feats})
        if len(df) > 400:
            raise HTTPException(422, {"champ": "meteo", "erreur": "au plus 400 jours par requête"})
        df = df[["date"] + feats]                                # minimisation : autres colonnes ignorées
        try:
            rows = st.MeteoDay.validate_python(df.replace({np.nan: None}).to_dict("records"))
        except ValidationError as e:
            raise HTTPException(422, {"champ": "meteo", "erreur": _msgs(e)}) from e
        return pd.DataFrame([r.model_dump() for r in rows])

    async def prepare(image, meteo, date):
        m = model_or_503()
        b_img = await read_upload(image, "image", (".npz",), s.api["max_image_bytes"])
        b_met = await read_upload(meteo, "meteo", (".csv",), s.api["max_meteo_bytes"])
        if b_img is None and b_met is None:
            raise HTTPException(422, {"erreur": "au moins une modalité est requise : fichier `image` (.npz) "
                                                "et/ou `meteo` (.csv)"})
        warnings, missing, rec = [], [], {}
        patch = parse_image(b_img, m) if b_img is not None else None
        df = parse_meteo(b_met, m) if b_met is not None else None
        try:
            day = TypeAdapter(dt.date).validate_python(date) if date else None
        except ValidationError as e:
            raise HTTPException(422, {"champ": "date", "erreur": "date attendue au format AAAA-MM-JJ"}) from e
        day = day or (patch.date if patch is not None else None)
        if day is None and df is not None:
            day = (pd.to_datetime(df["date"]).max() + pd.Timedelta(days=1)).date()

        x_img = None
        if patch is None:
            missing.append("image")
            obs.MISSING.labels("image", "absente").inc()
        else:
            f = m.features.image(patch.bands, patch.scl, patch.band_names)
            rec.update(cloud_frac=round(f.cloud_frac, 4), image_status=f.status)
            if f.x is None:
                missing.append("image")
                obs.MISSING.labels("image", f.status).inc()
                warnings.append(f"image rejetée ({f.status} : {100 * f.cloud_frac:.0f} % de nuages, "
                                f"{100 * f.nodata_frac:.0f} % sans donnée) : même règle qu'à l'entraînement")
            else:
                x_img = f.x
                rec["channel_means"] = [round(v, 4) for v in f.channel_means]
        x_met = None
        if df is None:
            missing.append("meteo")
            obs.MISSING.labels("meteo", "absente").inc()
        else:
            try:
                mf = m.features.meteo(df, pd.Timestamp(day))
            except InputError as e:
                raise HTTPException(422, {"champ": e.field, "erreur": str(e)}) from e
            x_met = mf.x
            rec["meteo_means"] = [round(float(v), 4) for v in mf.raw.mean(0)]
            if mf.n_interpolated:
                warnings.append(f"{mf.n_interpolated} valeur(s) météo manquante(s) interpolée(s)")
        if x_img is None and x_met is None:
            raise HTTPException(422, {"erreur": "aucune modalité utilisable", "avertissements": warnings})
        return m, x_img, x_met, missing, warnings, rec

    def respond(m, out, missing, warnings, t0) -> PredictResponse:
        mode = out["route"]
        R = m.routes
        if mode != "fusion":
            warnings.append(f"mode dégradé « {mode} » : AUC-PR de référence au test {R[mode]['test']['auprc']:.2f} "
                            f"(contre {R['fusion']['test']['auprc']:.2f} avec les deux modalités)")
        used = [x for x in ("image", "meteo") if x not in missing]
        return PredictResponse(prediction=out["prediction"], confidence=round(out["confidence"], 4),
                               probability_stress=round(out["probability_stress"], 4), threshold=out["threshold"],
                               modalities_used=used, missing_modalities=missing, mode=mode, warnings=warnings,
                               model_version=m.label, request_id=uuid.uuid4().hex,
                               latency_ms=round(1000 * (time.perf_counter() - t0), 2))

    def log_prediction(resp: PredictResponse, out: dict, rec: dict, period: Optional[str]) -> None:
        obs.PREDICTIONS.labels(resp.prediction, resp.mode).inc()
        obs.PROBA.observe(resp.probability_stress)
        emb = out.get("emb_image")
        st.plog.write({"type": "prediction", "request_id": resp.request_id, "period": period,
                       "model_version": resp.model_version, "mode": resp.mode, "missing": resp.missing_modalities,
                       "prob": resp.probability_stress, "prediction": resp.prediction, "latency_ms": resp.latency_ms,
                       **rec, "emb_image": None if emb is None else [round(float(v), 4) for v in emb]})

    # ------------------------------------------------------------------------------------ points d'accès
    @app.get("/", include_in_schema=False)
    def root():
        return {"service": "projet7-stress-hydrique", "docs": "/docs", "health": "/health"}

    @app.post("/predict", response_model=PredictResponse)
    async def predict(image: Optional[UploadFile] = File(None, description="patch Sentinel-2 .npz"),
                      meteo: Optional[UploadFile] = File(None, description="série météo journalière .csv"),
                      date: Optional[str] = Form(None, description="date de l'image AAAA-MM-JJ"),
                      x_period: Optional[str] = Header(None, max_length=32)):
        t0 = time.perf_counter()
        m, x_img, x_met, missing, warnings, rec = await prepare(image, meteo, date)
        out = m.predict(x_img, x_met)
        resp = respond(m, out, missing, warnings, t0)
        log_prediction(resp, out, rec, x_period)
        return resp

    @app.post("/explain", response_model=ExplainResponse)
    async def explain(image: Optional[UploadFile] = File(None), meteo: Optional[UploadFile] = File(None),
                      date: Optional[str] = Form(None)):
        t0 = time.perf_counter()
        m, x_img, x_met, missing, warnings, _ = await prepare(image, meteo, date)
        out = m.predict(x_img, x_met)
        ex = m.explain(x_img, x_met)
        return ExplainResponse(prediction=respond(m, out, missing, warnings, t0), explanation=ex)

    @app.post("/feedback")
    def feedback(fb: Feedback):
        st.plog.write({"type": "feedback", "request_id": fb.request_id, "label": fb.label})
        obs.FEEDBACK.labels(str(fb.label)).inc()
        return {"enregistre": True}

    @app.get("/health", response_model=HealthResponse)
    def health():
        ok = st.model is not None
        body = HealthResponse(status="ok" if ok else "degraded", model_loaded=ok,
                              model_version=st.model.label if ok else None,
                              uptime_s=round(time.time() - st.started, 1), last_error=st.error)
        return JSONResponse(body.model_dump(), status_code=200 if ok else 503)

    @app.get("/model-info", response_model=ModelInfo)
    def model_info():
        m, f = model_or_503(), st.fetched
        c = m.conf
        return ModelInfo(name=f.name, version=f.version, alias=f.alias, run_id=f.run_id,
                         registered_at=(dt.datetime.utcfromtimestamp(f.created / 1000).isoformat() + "Z"
                                        if f.created else None),
                         trained_at=c["champion"].get("trained_at"), packaged_at=c["created_utc"],
                         git_commit=c["git_commit"], data_version=c["data_version"],
                         champion=c["champion"], fallback=c["fallback"], threshold_policy=c["threshold_policy"],
                         modes=c["routes"], model_card="/model-card", model_card_repo=REPO_CARD)

    @app.get("/model-card", response_class=PlainTextResponse)
    def model_card():
        model_or_503()
        return st.card or f"Fiche du modèle : {REPO_CARD}"

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/admin/reload")
    def reload():
        try:
            changed = st.load()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, {"erreur": f"registre indisponible : {e}"}) from e
        return {"changement": changed, "model_version": st.model.label if st.model else None}

    return app


def _msgs(e: ValidationError, n: int = 10) -> list:
    return [f"{'.'.join(str(x) for x in err['loc'])} : {err['msg']}" for err in e.errors()[:n]]


app = create_app()
