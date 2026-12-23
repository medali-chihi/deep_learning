"""Test de fumée de l'interface Streamlit : chaque page s'exécute sans erreur, y compris l'explorateur avec une
source retirée. Ignoré si les données préparées ou les modèles sont absents (dvc pull / dvc repro non lancés)."""
from pathlib import Path

import pytest

from src.common import load_config

pytest.importorskip("streamlit")
CFG = load_config("configs/params.yaml")
P = CFG["paths"]
HAVE = (Path(P["splits_dir"]) / "test.csv").exists() and any(Path(P["models_dir"]).glob("*.pt"))
pytestmark = pytest.mark.skipif(not HAVE, reason="données préparées ou modèles absents")
PAGES = ["accueil", "lexique", "donnees", "architecture", "explorateur", "resultats", "experiences", "pipeline"]
if (Path(CFG["t5"]["out_dir"]) / "eval" / "metrics.json").exists():
    PAGES.append("t5")


@pytest.fixture(scope="module")
def app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file("../app/demo.py", default_timeout=300)


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(app, page):
    app.switch_page(f"views/{page}.py").run()
    assert not app.exception, app.exception


def test_explorer_guided_examples_and_missing_modality(app):
    app.switch_page("views/explorateur.py").run()
    examples = app.selectbox[0].options
    assert len(examples) >= 3
    for ex in examples:
        app.selectbox[0].set_value(ex).run()
        assert not app.exception, (ex, app.exception)
    app.radio[1].set_value("Retirer l'image (comme un ciel couvert)").run()
    assert not app.exception, app.exception
    app.radio[0].set_value("🧭 Choisir parcelle et date").run()
    assert not app.exception, app.exception
