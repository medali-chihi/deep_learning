"""Tests de la tâche 6 : paquet d'inférence (ONNX, non-régression), cohérence entraînement / inférence, API
(cas nominal, modalité manquante, entrées invalides, explications, métriques), registre (promotion et rechargement
à chaud), monitoring de dérive et jeu de données du réentraînement.

Les tests de l'API utilisent un paquet SYNTHÉTIQUE (modèles initialisés au hasard) enregistré dans un registre
MLflow temporaire : ils tournent sans les données ni les modèles du projet (CI). Le test de cohérence sur les
vraies données est sauté si data/raw et data/processed sont absents.
"""
import copy
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.common import load_config
from src.data.dataset import MultimodalDataset
from src.models.multimodal import MultimodalModel
from src.monitoring.drift import Reference, evaluate, mmd_stat, psi
from src.monitoring.retrain import DarkenedDataset
from src.serving.export import ServingGraph, attach_config, export_onnx, threshold_for_recall
from src.serving.features import preprocessing_config

BASE = load_config("configs/params.yaml")
DIMS = {"image": 10, "meteo": 9}
FEATS = BASE["meteo"]["parameters"]
BANDS = BASE["sentinel2"]["bands"]
CHANNELS = [b for b in BANDS if b not in BASE["alignment"]["image_bands_exclude"]] + ["ndvi"]
ROUTES = ("fusion", "image_seule", "meteo_seule")


# ----------------------------------------------------------------------------------------------- paquet synthétique
def synthetic_package(pkg: Path, seed: int = 0) -> Path:
    torch.manual_seed(seed)
    fusion = MultimodalModel(BASE["model"], "concat", DIMS).eval()
    fallback = MultimodalModel(BASE["model"], "meteo_only", DIMS).eval()
    pkg.mkdir(parents=True, exist_ok=True)
    ex = {"image": np.random.rand(2, 10, 64, 64).astype(np.float32), "meteo": np.random.rand(2, 30, 9).astype(
        np.float32), "mask_image": np.ones(2, np.float32), "mask_meteo": np.ones(2, np.float32)}
    export_onnx(ServingGraph(fusion, fallback).eval(), ex, pkg / "model.onnx", 17)
    stats = {"image": {"channels": CHANNELS, "mean": [0.15] * 8 + [0.4], "std": [0.08] * 8 + [0.2]},
             "meteo": {"features": FEATS, "mean": [15, 20, 10, 2, 70, 12, 3, 0.5, 0.5],
                       "std": [5, 5, 5, 4, 10, 5, 1, 0.2, 0.2]}}
    met = {"auprc": 0.8, "recall": 0.8, "precision": 0.7}
    conf = {"name": "projet7-stress-hydrique", "created_utc": "2026-12-22T00:00:00Z", "git_commit": "test" * 10,
            "git_dirty": "False", "dvc_lock_md5": "x", "data_version": {"data/processed/samples": "abc"},
            "champion": {"variant": "concat", "seed": seed, "origine": "test"},
            "fallback": {"variant": "meteo_only", "seed": seed}, "labels": {"0": "pas_de_stress", "1": "stress"},
            "inputs": {"image_shape": [10, 64, 64], "meteo_shape": [30, 9], "image_channels": CHANNELS,
                       "meteo_features": FEATS},
            "norm_stats": stats, "preprocessing": preprocessing_config(BASE),
            "threshold_policy": {"policy": "recall_target", "recall_target": 0.8},
            "routes": {r: {"temperature": 1.5, "threshold": 0.5, "val": met, "test": met} for r in ROUTES},
            "onnx": {"opset": 17}, "non_regression": {"max_abs_diff": 0.0, "atol": 1e-4, "details": {}}}
    (pkg / "serving_config.json").write_text(json.dumps(conf), encoding="utf-8")
    attach_config(pkg / "model.onnx", conf)
    rng = np.random.default_rng(seed)
    thr = {"mmd_sigma2": 50.0, "mmd2_image": 0.1, "luminosite_bas": -0.2, "luminosite_haut": 0.2,
           "ks_meteo_max": 0.5, "psi_predictions": 1.0}
    np.savez_compressed(pkg / "reference.npz", emb_image=rng.normal(size=(100, 64)).astype(np.float32),
                        channel_means=rng.normal(0, 0.05, size=(100, 9)).astype(np.float32),
                        meteo_means=rng.normal(size=(100, 9)).astype(np.float32),
                        prob_val=rng.random(60).astype(np.float32), y_val=(rng.random(60) < 0.2).astype(np.int8),
                        thresholds=json.dumps(thr))
    (pkg / "MODEL_CARD.md").write_text("# Fiche de test\n", encoding="utf-8")
    return pkg


def raw_request(date="2025-01-15", dn=1500, scl_class=4, meteo=True, image=True, days=40, **meteo_override):
    files = {}
    if image:
        rng = np.random.default_rng(0)
        bands = (dn + rng.integers(-300, 300, size=(10, 64, 64))).astype(np.uint16)
        buf = io.BytesIO()
        np.savez_compressed(buf, bands=bands, scl=np.full((64, 64), scl_class, np.uint8), band_names=np.array(BANDS),
                            date=np.array(date))
        files["image"] = ("patch.npz", buf.getvalue(), "application/octet-stream")
    if meteo:
        d = pd.date_range(end=pd.Timestamp(date) - pd.Timedelta(days=1), periods=days)
        df = pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "T2M": 12.0, "T2M_MAX": 17.0, "T2M_MIN": 7.0,
                           "PRECTOTCORR": 1.5, "RH2M": 75.0, "ALLSKY_SFC_SW_DWN": 11.0, "WS2M": 3.0, "GWETTOP": 0.6,
                           "GWETROOT": 0.6, "site_id": "parcelle", "lat": 36.7, "lon": 9.1})
        for k, v in meteo_override.items():
            df.loc[df.index[-1], k] = v
        files["meteo"] = ("meteo.csv", df.to_csv(index=False).encode(), "text/csv")
    return files


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """Registre MLflow temporaire + paquet synthétique enregistré (alias champion) + client de l'API."""
    from fastapi.testclient import TestClient

    from src.serving.api import create_app
    from src.serving.registry import register
    tmp = tmp_path_factory.mktemp("t6")
    env = {"MLFLOW_TRACKING_URI": f"sqlite:///{(tmp / 'reg.db').as_posix()}", "PREDICTION_LOG": str(tmp / "pred.jsonl"),
           "MODEL_CACHE_DIR": str(tmp / "cache"), "RELOAD_INTERVAL_S": "3600", "LOAD_RETRIES": "1",
           "MLFLOW_ARTIFACT_LOCATION": (tmp / "artefacts").as_uri()}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    register(synthetic_package(tmp / "pkg1"), "projet7-stress-hydrique", "champion", "t6-test",
             env["MLFLOW_TRACKING_URI"])
    app = create_app()
    with TestClient(app) as client:
        yield {"client": client, "app": app, "tmp": tmp, "uri": env["MLFLOW_TRACKING_URI"]}
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


# ----------------------------------------------------------------------------------------------- partie A
def test_onnx_matches_pytorch_for_every_mode(tmp_path):
    import onnxruntime as ort
    torch.manual_seed(1)
    fusion = MultimodalModel(BASE["model"], "concat", DIMS).eval()
    fallback = MultimodalModel(BASE["model"], "meteo_only", DIMS).eval()
    n = 5
    img, met = torch.randn(n, 10, 64, 64), torch.randn(n, 30, 9)
    ex = {"image": img.numpy(), "meteo": met.numpy(), "mask_image": np.ones(n, np.float32),
          "mask_meteo": np.ones(n, np.float32)}
    export_onnx(ServingGraph(fusion, fallback).eval(), ex, tmp_path / "m.onnx", 17)
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    one, zero = torch.ones(n), torch.zeros(n)
    with torch.no_grad():
        ref = {"fusion": fusion({"image": img, "meteo": met}, {"image": one, "meteo": one})["logit"],
               "image_seule": fusion({"image": img, "meteo": met}, {"image": one, "meteo": zero})["logit"],
               "meteo_seule": fallback({"meteo": met}, {"meteo": one})["logit"]}
    for r, (mi, mm) in {"fusion": (1, 1), "image_seule": (1, 0), "meteo_seule": (0, 1)}.items():
        feed = {**ex, "mask_image": np.full(n, mi, np.float32), "mask_meteo": np.full(n, mm, np.float32)}
        got = sess.run(["logit"], feed)[0]
        np.testing.assert_allclose(got, ref[r].numpy(), atol=1e-4, err_msg=r)
    single = {k: v[:1] for k, v in ex.items()}                       # axe de lot dynamique
    np.testing.assert_allclose(sess.run(["logit"], single)[0], ref["fusion"][:1].numpy(), atol=1e-4)


def test_threshold_for_recall_meets_target():
    y = np.array([0, 0, 1, 1, 1, 1, 0, 1])
    p = np.array([.1, .2, .9, .8, .3, .7, .6, .4])
    thr = threshold_for_recall(y, p, 0.8)
    assert ((p >= thr) & (y == 1)).sum() / y.sum() >= 0.8
    assert thr == 0.4


@pytest.mark.skipif(not (Path("data/raw/sentinel2").exists() and Path("data/processed/index.csv").exists()),
                    reason="données du projet absentes (dvc pull)")
def test_inference_preprocessing_matches_training_pipeline():
    """Même exemple brut -> même représentation que le Dataset d'entraînement (exactement)."""
    from src.monitoring.stream import RequestFactory
    from src.preprocessing.normalize import NormStats
    from src.serving.features import FeatureBuilder
    fb = FeatureBuilder(BASE, NormStats.from_file(Path(BASE["paths"]["splits_dir"]) / "norm_stats.json"))
    rf = RequestFactory(BASE)
    for split in ("train", "val", "test"):
        ds = MultimodalDataset(BASE, split)
        for i in range(0, len(ds), max(len(ds) // 5, 1)):
            it = ds._load(i)
            q = rf.build(ds.items.iloc[i].sample_id)
            z = np.load(io.BytesIO(q["files"]["image"][1]))
            f = fb.image(z["bands"], z["scl"], list(z["band_names"]))
            m = fb.meteo(pd.read_csv(io.BytesIO(q["files"]["meteo"][1])), pd.Timestamp(q["date"]))
            np.testing.assert_array_equal(f.x, it["image"])
            np.testing.assert_array_equal(m.x, it["meteo"])


# ----------------------------------------------------------------------------------------------- partie B : API
def test_health_and_model_info(served):
    c = served["client"]
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["model_version"] == "projet7-stress-hydrique:1"
    info = c.get("/model-info").json()
    assert info["version"] == "1" and set(info["modes"]) == set(ROUTES) and info["model_card"] == "/model-card"
    assert "Fiche de test" in c.get("/model-card").text


def test_predict_nominal(served):
    r = served["client"].post("/predict", files=raw_request())
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["mode"] == "fusion" and b["modalities_used"] == ["image", "meteo"] and b["missing_modalities"] == []
    assert b["prediction"] in ("stress", "pas_de_stress") and 0.5 <= b["confidence"] <= 1
    assert b["model_version"] == "projet7-stress-hydrique:1" and b["latency_ms"] > 0


@pytest.mark.parametrize("kw, mode, missing", [({"image": False}, "meteo_seule", ["image"]),
                                               ({"meteo": False}, "image_seule", ["meteo"]),
                                               ({"scl_class": 9}, "meteo_seule", ["image"])])
def test_predict_missing_or_rejected_modality(served, kw, mode, missing):
    data = {"date": "2025-01-15"} if not kw.get("image", True) else None
    r = served["client"].post("/predict", files=raw_request(**kw), data=data)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["mode"] == mode and b["missing_modalities"] == missing
    assert any("mode dégradé" in w for w in b["warnings"])
    if kw.get("scl_class") == 9:
        assert any("image rejetée" in w for w in b["warnings"])


def test_invalid_inputs_return_explicit_errors(served):
    c = served["client"]
    assert c.post("/predict").status_code == 422
    f = raw_request()
    assert c.post("/predict", files={**f, "image": ("x.png", b"abc", "image/png")}).json()["detail"]["champ"] == "image"
    buf = io.BytesIO()
    np.savez(buf, bands=np.zeros((10, 32, 32), np.uint16), scl=np.zeros((32, 32), np.uint8), band_names=np.array(BANDS))
    r = c.post("/predict", files={**f, "image": ("p.npz", buf.getvalue(), "application/octet-stream")})
    assert r.status_code == 422 and "forme" in str(r.json()["detail"]["erreur"])
    r = c.post("/predict", files={**f, "meteo": ("m.csv", b"date,T2M\n2025-01-01,3\n", "text/csv")})
    assert r.status_code == 422 and "colonnes manquantes" in r.json()["detail"]["erreur"]
    r = c.post("/predict", files=raw_request(RH2M=150.0))
    assert r.status_code == 422 and "RH2M" in str(r.json()["detail"]["erreur"])
    r = c.post("/predict", files=raw_request(days=20))
    assert r.status_code == 422 and "30 jours" in r.json()["detail"]["erreur"]
    r = c.post("/predict", files={"image": ("p.npz", b"0" * 2_000_001, "application/octet-stream")})
    assert r.status_code == 413
    assert c.post("/predict", files=f, data={"date": "15/01/2025"}).status_code == 422


def test_explain_shapley_is_efficient(served):
    r = served["client"].post("/explain", files=raw_request())
    assert r.status_code == 200, r.text
    ex = r.json()["explanation"]
    m = ex["modalities"]
    np.testing.assert_allclose(m["phi_image"] + m["phi_meteo"], ex["logit"] - m["logit_sans_modalite"], atol=1e-4)
    assert set(ex["meteo"]["variables"]) == set(FEATS) and set(ex["image"]["canaux"]) == set(CHANNELS)
    assert np.array(ex["image"]["carte_occlusion"]).shape == (8, 8)


def test_feedback_metrics_and_minimised_log(served):
    c = served["client"]
    rid = c.post("/predict", files=raw_request()).json()["request_id"]
    assert c.post("/feedback", json={"request_id": rid, "label": 1}).status_code == 200
    assert c.post("/feedback", json={"request_id": "pas-un-id", "label": 1}).status_code == 422
    text = c.get("/metrics").text
    assert 'api_model_info{name="projet7-stress-hydrique",version="1"} 1.0' in text
    assert "api_requests_total" in text and "api_predictions_total" in text
    text_log = Path(os.environ["PREDICTION_LOG"]).read_text(encoding="utf-8")
    assert rid in text_log and '"type":"feedback"' in text_log and "parcelle" not in text_log
    keys = set().union(*(json.loads(ln) for ln in text_log.splitlines()))
    allowed = {"ts", "type", "request_id", "period", "model_version", "mode", "missing", "prob", "prediction",
               "latency_ms", "cloud_frac", "image_status", "channel_means", "meteo_means", "emb_image", "label"}
    assert keys <= allowed, keys - allowed                            # minimisation : rien d'autre n'est conservé


def test_promotion_is_picked_up_without_restart(served):
    from src.serving.registry import promote, register, resolve
    reg = register(synthetic_package(served["tmp"] / "pkg2", seed=1), "projet7-stress-hydrique", "challenger",
                   "t6-test", served["uri"])
    st = served["app"].state.st
    assert st.load() is False                                         # challenger seul : le champion ne change pas
    promote("projet7-stress-hydrique", reg["version"], served["uri"])
    assert st.load() is True and st.model.version == reg["version"]
    assert str(resolve("projet7-stress-hydrique", "precedent", served["uri"]).version) == "1"
    assert served["client"].get("/health").json()["model_version"].endswith(f":{reg['version']}")


# ----------------------------------------------------------------------------------------------- partie D
def test_drift_statistics():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 8))
    assert mmd_stat(x, rng.normal(size=(40, 8)), 16.0) < mmd_stat(x, rng.normal(1.5, size=(40, 8)), 16.0)
    p = rng.random(500)
    assert psi(p, p) < 1e-6 and psi(p, p ** 4) > 0.25


def test_evaluate_raises_alert_after_consecutive_drifted_periods(tmp_path):
    pkg = synthetic_package(tmp_path / "pkg")
    ref = Reference(pkg / "reference.npz")
    rng = np.random.default_rng(0)
    rows = []
    for k in range(6):
        shift = 0.0 if k < 3 else 0.6                               # dérive de luminosité à partir de P03
        for i in range(40):
            rows.append({"type": "prediction", "request_id": f"{k}{i}", "period": f"P{k:02d}", "ts": k * 100 + i,
                         "model_version": "m:1", "mode": "fusion", "missing": [], "prediction": "pas_de_stress",
                         "prob": float(rng.choice(ref.prob)), "emb_image": rng.normal(size=64).tolist(),
                         "channel_means": (rng.normal(0, 0.05, size=9) - shift).tolist(),
                         "meteo_means": rng.normal(size=9).tolist()})
    per = evaluate(pd.DataFrame(rows), ref, BASE["t6"]["monitoring"], FEATS)
    assert per["derive_image"].tolist()[:3] == [False] * 3 and per["derive_image"].iloc[3:].all()
    assert per["alerte_image"].tolist() == [False, False, False, False, True, True]   # 2 périodes consécutives


def test_delayed_labels_reach_the_performance_monitor(tmp_path):
    """Le journal mêle prédictions et retours (/feedback) : les labels doivent être rattachés aux prédictions."""
    from src.monitoring.drift import load_log
    ref = Reference(synthetic_package(tmp_path / "pkg") / "reference.npz")
    rng, lines = np.random.default_rng(1), []
    for k in range(3):
        for i in range(30):
            rid, y = f"{k:02d}{i:030d}", int(i % 3 == 0)
            lines.append({"ts": k * 100 + i, "type": "prediction", "request_id": rid, "period": f"P{k:02d}",
                          "model_version": "m:1", "mode": "fusion", "missing": [], "prob": 0.9 if y else 0.1,
                          "prediction": "stress" if y else "pas_de_stress",
                          "emb_image": rng.normal(size=64).tolist(), "channel_means": rng.normal(size=9).tolist(),
                          "meteo_means": rng.normal(size=9).tolist()})
            lines.append({"ts": k * 100 + i + 0.5, "type": "feedback", "request_id": rid, "label": y})
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    pred, fb = load_log(log)
    assert len(fb) == 90 and pred["label"].notna().all()
    per = evaluate(pred, ref, {**BASE["t6"]["monitoring"], "min_period_size": 20}, FEATS)
    assert per["n_etiquettes"].tolist() == [30, 30, 30]
    assert per["rappel"].iloc[-1] == 1.0 and per["auprc"].iloc[-1] == 1.0


def test_darkened_dataset_is_the_training_pipeline_at_factor_one(processed):
    base, dark = MultimodalDataset(processed, "test"), DarkenedDataset(processed, "test", factor=1.0)
    for i in range(4):
        np.testing.assert_array_equal(base[i]["inputs"]["image"].numpy(), dark[i]["inputs"]["image"].numpy())
        np.testing.assert_array_equal(base[i]["inputs"]["meteo"].numpy(), dark[i]["inputs"]["meteo"].numpy())
    half = DarkenedDataset(copy.deepcopy(processed), "test", factor=0.5)
    assert not np.allclose(half[0]["inputs"]["image"].numpy(), base[0]["inputs"]["image"].numpy())
