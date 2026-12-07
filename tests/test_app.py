"""Test de fumée de la démo Streamlit : la page s'exécute sans erreur, y compris avec une modalité masquée.
Ignoré si les données préparées ou les modèles sont absents (dvc pull / dvc repro non lancés)."""
from pathlib import Path

import pytest

from src.common import load_config

pytest.importorskip("streamlit")
CFG = load_config("configs/params.yaml")
P = CFG["paths"]
HAVE = (Path(P["splits_dir"]) / "test.csv").exists() and any(Path(P["models_dir"]).glob("*.pt"))
pytestmark = pytest.mark.skipif(not HAVE, reason="données préparées ou modèles absents")


def test_demo_runs_and_handles_missing_modality():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app/demo.py", default_timeout=180).run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 1
    at.sidebar.checkbox[0].check().run()               # masquer l'image
    assert not at.exception, at.exception
    at.sidebar.radio[0].set_value("val").run()
    assert not at.exception, at.exception
