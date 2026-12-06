"""Tests unitaires des fonctions de base (sans réseau, données synthétiques)."""
import numpy as np
import pandas as pd
import pytest

from src.alignment.build_samples import meteo_window, ndmi_threshold
from src.common import load_config, meteo_period, season_of
from src.ingestion.sentinel2 import patch_status, select_candidates
from src.ingestion.sites import haversine_km, worldcover_tiles
from src.preprocessing.sentinel2 import normalized_diff
from src.splitting.split import assign_split, check_no_leakage

CFG = load_config("configs/params.yaml")


@pytest.mark.parametrize("date,season", [
    ("2019-11-01", "2019-2020"), ("2020-05-31", "2019-2020"),
    ("2023-12-15", "2023-2024"), ("2025-03-03", "2024-2025"),
])
def test_season_of(date, season):
    assert season_of(date, 11) == season


def test_meteo_period_starts_window_days_before_study():
    start, end = meteo_period(CFG)
    gap = pd.Timestamp(CFG["period"]["start"]) - pd.Timestamp(start)
    assert gap == pd.Timedelta(days=CFG["alignment"]["window_days"])
    assert end == CFG["period"]["end"]


def test_normalized_diff_values_and_zero_division():
    a, b = np.array([0.4, 0.0, 0.2], np.float32), np.array([0.2, 0.0, 0.2], np.float32)
    out = normalized_diff(a, b)
    assert out[0] == pytest.approx(1 / 3)
    assert np.isnan(out[1])                      # 0/0 -> NaN, pas d'erreur
    assert out[2] == 0


def test_patch_status_thresholds():
    scl = np.full((64, 64), 4, np.uint8)         # 4 = végétation
    assert patch_status(CFG, scl)[2] == "kept"
    scl[:24] = 9                                 # 37,5 % de nuages denses
    assert patch_status(CFG, scl)[2] == "rejected_cloud"
    scl[:] = 4
    scl[:8] = 0                                  # 12,5 % de no-data
    assert patch_status(CFG, scl)[2] == "rejected_nodata"


def test_select_candidates_dedup_and_season_filter():
    def item(i, date, cloud):
        return {"id": f"S2A_32SNF_{date.replace('-', '')}_{i}_L2A",
                "properties": {"datetime": f"{date}T10:00:00Z", "eo:cloud_cover": cloud}}
    feats = [item(0, "2021-01-10", 5), item(1, "2021-01-10", 20),   # même date : la version retraitée (1) gagne
             item(0, "2021-07-10", 1)]                               # juillet : hors saison
    out = select_candidates(CFG, feats, seed=0)
    assert [f["id"] for f in out] == ["S2A_32SNF_20210110_1_L2A"]


def test_meteo_window_is_strictly_before_image_date():
    idx = pd.date_range("2021-01-01", "2021-03-01")
    met = pd.DataFrame({"x": np.arange(len(idx))}, index=idx)
    w = meteo_window(met, pd.Timestamp("2021-02-15"), 30)
    assert len(w) == 30
    assert w.index.max() == pd.Timestamp("2021-02-14")
    assert w.index.min() == pd.Timestamp("2021-01-16")


def test_ndmi_threshold_monthly_and_train_only():
    # janvier : NDMI train 0.0..0.3 ; mars : 0.4..0.7 ; la saison de test (valeurs -5) ne doit rien changer
    df = pd.DataFrame({
        "season": ["2019-2020"] * 8 + ["2024-2025"] * 2,
        "date": ["2020-01-05", "2020-01-10", "2020-01-15", "2020-01-20",
                 "2020-03-05", "2020-03-10", "2020-03-15", "2020-03-20", "2025-01-10", "2025-03-10"],
        "ndmi_mean": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, -5, -5]})
    thr, desc = ndmi_threshold(CFG, df)
    p = CFG["alignment"]["label"]["ndmi_percentile"]
    assert desc[1] == pytest.approx(np.percentile([0.0, 0.1, 0.2, 0.3], p), abs=1e-4)
    assert desc[3] == pytest.approx(np.percentile([0.4, 0.5, 0.6, 0.7], p), abs=1e-4)
    assert thr.iloc[8] == pytest.approx(desc[1], abs=1e-4)      # test de janvier -> seuil de janvier


def test_assign_split_by_season():
    df = pd.DataFrame({"season": ["2019-2020", "2023-2024", "2024-2025", "2018-2019"]})
    assert assign_split(CFG, df).tolist()[:3] == ["train", "val", "test"]
    assert pd.isna(assign_split(CFG, df).iloc[3])


def test_leakage_detected_when_windows_overlap():
    ok = pd.DataFrame({"split": ["train", "val"], "date": ["2023-05-20", "2023-11-20"],
                       "meteo_start": ["2023-04-20", "2023-10-21"]})
    check_no_leakage(ok)                          # saisons séparées par l'été : pas d'erreur
    leak = pd.DataFrame({"split": ["train", "val"], "date": ["2023-05-20", "2023-05-30"],
                         "meteo_start": ["2023-04-20", "2023-04-30"]})
    with pytest.raises(RuntimeError, match="Fuite"):
        check_no_leakage(leak)


def test_geo_helpers():
    assert haversine_km(36.0, 9.0, 36.0, 9.0) == 0
    assert haversine_km(36.0, 9.0, 37.0, 9.0) == pytest.approx(111.2, abs=0.5)
    assert worldcover_tiles(36.35, 36.95, 8.55, 9.6) == ["N36E006", "N36E009"]


def test_config_has_no_label_bands_in_model_input():
    excluded = set(CFG["alignment"]["image_bands_exclude"])
    assert {"nir08", "swir16"} <= excluded
    assert "ndmi" not in CFG["alignment"]["image_extra_channels"]
