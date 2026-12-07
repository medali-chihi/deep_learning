"""Fonctions partagées par les pages de l'interface.

Lecture seule des sorties du pipeline (configs/, data/processed, models/, reports/), de MLflow, de Git et de
DVC : l'interface ne recalcule aucune donnée et n'entraîne aucun modèle. Les seuils viennent de la config et
des points de contrôle ; les constantes ci-dessous ne servent qu'à l'affichage.
"""
import copy
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml

from src.common import load_config
from src.data.dataset import MultimodalDataset, collate
from src.evaluate import load_model

ROOT = Path(__file__).resolve().parents[1]
CONFIG = os.environ.get("PROJET7_CONFIG", "configs/params.yaml")

# ------------------------------------------------------------------ affichage
# Palette catégorielle validée (ordre fixe, une couleur par entité), déclinée pour le thème clair et le thème
# sombre (mêmes teintes, pas recalculés pour la surface), + couleurs d'état réservées.
PALETTES = {
    "light": {"series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
              "surface": "#ffffff", "text": "#191919", "text2": "#666666", "ink": "#333333", "muted": "#d9d9d9"},
    "dark": {"series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
             "surface": "#0e1117", "text": "#efefef", "text2": "#9c9c9c", "ink": "#d0d0d0", "muted": "#3d4250"},
}
STRESS, NEUTRAL = "#dc3c3d", "#8c8c8c"


def theme() -> str:
    """Thème affiché : celui imposé par .streamlit/config.toml (theme.base) ; à défaut, celui du navigateur.
    (st.context.theme renvoie la préférence du navigateur, pas le thème imposé par la config.)"""
    base = st.get_option("theme.base")
    if base in PALETTES:
        return base
    try:
        t = st.context.theme.type
    except Exception:
        t = None
    return t if t in PALETTES else "light"


def pal() -> dict:
    return PALETTES[theme()]
SPLIT_NAMES = {"train": "Entraînement", "val": "Validation", "test": "Test"}
SPLIT_SEASONS = {"train": "2019-20 à 2022-23", "val": "2023-24", "test": "2024-25"}
NAMES = {"image_only": "Image seule", "meteo_only": "Météo seule", "late": "Fusion tardive",
         "concat": "Fusion par concaténation", "gmu": "Fusion GMU (retenue)"}
SHORT = {"image_only": "Image seule", "meteo_only": "Météo seule", "late": "Fusion tardive",
         "concat": "Concaténation", "gmu": "GMU"}


def how_to_read(text: str) -> None:
    """Encadré « Comment lire » placé sous chaque graphique."""
    st.caption(f"📖 **Comment lire** : {text}")


def page_header(title: str, intro: str) -> None:
    st.title(title)
    st.markdown(f"<p style='font-size:1.08rem;opacity:.78;margin-top:-0.6rem'>{intro}</p>", unsafe_allow_html=True)


# Fonds translucides : lisibles sur le thème clair comme sur le sombre (le texte garde la couleur du thème).
TINT = {"blue": "rgba(51,140,237,.15)", "green": "rgba(0,168,136,.15)", "yellow": "rgba(242,166,0,.17)",
        "pink": "rgba(226,77,139,.15)", "gray": "rgba(140,140,140,.14)"}


def flow(columns: list, height: int = 0) -> None:
    """Schéma en colonnes reliées par des flèches. columns = [(titre, couleur de fond, [(nom, description)])]."""
    css = ("<style>.flow{display:flex;align-items:stretch;gap:6px;margin:6px 0 4px}"
           ".flow .col{flex:1;display:flex;flex-direction:column;gap:8px}"
           ".flow .ttl{font-size:.8rem;font-weight:600;opacity:.7;text-transform:uppercase;letter-spacing:.03em}"
           ".flow .box{border:1px solid rgba(128,128,128,.35);border-radius:10px;padding:10px 12px;flex:1;"
           "display:flex;flex-direction:column;justify-content:center}"
           ".flow .box b{font-size:1rem}.flow .box span{font-size:.86rem;opacity:.75;line-height:1.3}"
           ".flow .arr{display:flex;align-items:center;font-size:1.6rem;color:#8c8c8c;padding-top:18px}</style>")
    parts = []
    for i, (title, color, items) in enumerate(columns):
        if i:
            parts.append("<div class='arr'>➜</div>")
        boxes = "".join(f"<div class='box' style='background:{color}'><b>{n}</b><span>{d}</span></div>"
                        for n, d in items)
        parts.append(f"<div class='col'><div class='ttl'>{title}</div>{boxes}</div>")
    st.markdown(css + "<div class='flow'>" + "".join(parts) + "</div>", unsafe_allow_html=True)


def variant_scale(cfg: dict) -> alt.Scale:
    vs = [SHORT[v] for v in cfg["train"]["variants"]]
    return alt.Scale(domain=vs, range=pal()["series"][: len(vs)])


def fr(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


# ------------------------------------------------------------------ projet
@st.cache_resource(show_spinner="Chargement du projet…")
def project():
    cfg = copy.deepcopy(load_config(CONFIG))
    cfg["train"]["preload"] = False
    P = cfg["paths"]
    splits = pd.concat([pd.read_csv(Path(P["splits_dir"]) / f"{s}.csv").assign(split=s) for s in SPLIT_NAMES],
                       ignore_index=True)
    sites = pd.read_csv(P["sites_csv"])
    return cfg, splits, sites


def read_json(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data(show_spinner=False)
def raw_s2_index() -> pd.DataFrame:
    cfg = project()[0]
    p = Path(cfg["paths"]["raw_sentinel2"]) / "index.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def data_reports() -> dict:
    d = Path(project()[0]["paths"]["reports_dir"])
    return {"raw": read_json(d / "validation_raw.json"), "processed": read_json(d / "validation_processed.json"),
            "stats": read_json(d / "stats.json"), "label": read_json(Path(project()[0]["paths"]["processed"])
                                                                     / "label_params.json")}


@st.cache_data(show_spinner=False)
def results() -> dict:
    cfg = project()[0]
    R = Path(cfg["paths"]["results_dir"])
    runs = {}
    for v in cfg["train"]["variants"]:
        for s in cfg["train"]["seeds"]:
            r = read_json(Path(cfg["paths"]["runs_dir"]) / f"{v}_s{s}.json")
            if r:
                runs[(v, s)] = r
    sc = R / "plots" / "test_scores.csv"
    lc = R / "plots" / "learning_curves.csv"
    return {"metrics": read_json(R / "metrics.json"), "runs": runs,
            "scores": pd.read_csv(sc) if sc.exists() else pd.DataFrame(),
            "curves": pd.read_csv(lc) if lc.exists() else pd.DataFrame()}


# ------------------------------------------------------------------ modèles et prédictions
@st.cache_resource(show_spinner="Chargement des 15 modèles…")
def models() -> dict:
    cfg = project()[0]
    torch.set_num_threads(cfg["train"].get("num_threads", 4))
    out = {}
    for v in cfg["train"]["variants"]:
        for s in cfg["train"]["seeds"]:
            p = Path(cfg["paths"]["models_dir"]) / f"{v}_s{s}.pt"
            if p.exists():
                out[(v, s)] = load_model(p)
    return out


@st.cache_resource(show_spinner=False)
def dataset(split: str) -> MultimodalDataset:
    return MultimodalDataset(project()[0], split)


@st.cache_data(show_spinner="Calcul des prédictions des modèles…")
def split_predictions(split: str, drop: tuple = ()) -> dict:
    """Prédictions de tous les modèles sur tout un jeu. Pour chaque variante : probabilités [graines × N],
    seuils (choisis sur la validation), votes et portes GMU. Une modalité de `drop` est retirée (absente)."""
    cfg, ms, ds = project()[0], models(), dataset(split)
    out = {"sample_id": ds.items["sample_id"].tolist()}
    chunks = [list(range(i, min(i + 128, len(ds)))) for i in range(0, len(ds), 128)]
    batches = [collate([ds[i] for i in c]) for c in chunks]
    with torch.no_grad():
        for v in cfg["train"]["variants"]:
            mods = cfg["model"]["variants"][v]["modalities"]
            seeds = [s for s in cfg["train"]["seeds"] if (v, s) in ms]
            if not seeds or all(m in drop for m in mods):
                out[v] = None
                continue
            P, G, T = [], [], []
            for s in seeds:
                model, ck = ms[(v, s)]
                ps, gs = [], []
                for b in batches:
                    inputs, mask = dict(b["inputs"]), dict(b["mask"])
                    for m in drop:
                        inputs[m], mask[m] = None, torch.zeros_like(mask[m])
                    o = model(inputs, mask, b.get("lengths"))
                    ps.append(torch.sigmoid(o["logit"]).numpy())
                    if o["gate"] is not None:
                        gs.append(o["gate"].mean(1).numpy())
                P.append(np.concatenate(ps))
                T.append(ck["threshold"])
                if gs:
                    G.append(np.concatenate(gs))
            P, T = np.stack(P), np.array(T)[:, None]
            votes = (P >= T).sum(0)
            out[v] = {"p": P.mean(0), "p_seeds": P, "thr": T[:, 0], "votes": votes, "n": len(seeds),
                      "pred": (votes * 2 > len(seeds)).astype(int), "gate": np.stack(G).mean(0) if G else None}
    return out


def load_sample(sample_file: str) -> dict:
    cfg = project()[0]
    with np.load(Path(cfg["paths"]["processed_samples"]) / sample_file) as z:
        return {"image": z["image"], "valid": z["valid"].astype(bool), "meteo": z["meteo"],
                "channels": [str(c) for c in z["channels"]], "features": [str(f) for f in z["meteo_features"]]}


def rgb_array(s: dict, zoom: int = 5) -> np.ndarray:
    img, valid, ch = s["image"], s["valid"], s["channels"]
    rgb = np.stack([img[ch.index(c)] for c in ("red", "green", "blue")], -1).astype(float)
    px = rgb[valid] if valid.any() else rgb.reshape(-1, 3)
    lo, hi = np.percentile(px, (2, 98))
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    rgb[~valid] = 0.4 * rgb[~valid] + 0.6 * np.array([0.93, 0.5, 0.67])      # nuage masqué : rose
    return np.kron(rgb, np.ones((zoom, zoom, 1)))


def ndvi_array(s: dict, zoom: int = 5, vmax: float = 0.8) -> np.ndarray:
    import matplotlib
    ndvi = s["image"][s["channels"].index("ndvi")]
    rgba = matplotlib.colormaps["Greens"](np.clip(ndvi / vmax, 0, 1))[..., :3]
    rgba[~s["valid"]] = 0.85
    return np.kron(rgba, np.ones((zoom, zoom, 1)))


# ------------------------------------------------------------------ MLflow
@st.cache_data(ttl=60, show_spinner="Lecture de MLflow…")
def mlflow_runs() -> pd.DataFrame:
    import mlflow
    cfg = project()[0]
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    try:
        df = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment"]], order_by=["start_time ASC"])
    except Exception:                                           # base absente ou illisible
        return pd.DataFrame()
    return df


@st.cache_data(ttl=60, show_spinner=False)
def metric_history(run_id: str, key: str) -> pd.DataFrame:
    from mlflow.tracking import MlflowClient
    h = MlflowClient(project()[0]["mlflow"]["tracking_uri"]).get_metric_history(run_id, key)
    return pd.DataFrame({"époque": [m.step for m in h], "valeur": [m.value for m in h]})


@st.cache_data(ttl=300, show_spinner=False)
def mlflow_artifacts(run_id: str) -> list:
    from mlflow.tracking import MlflowClient
    c = MlflowClient(project()[0]["mlflow"]["tracking_uri"])
    out = []
    for a in c.list_artifacts(run_id):
        out += [x.path for x in c.list_artifacts(run_id, a.path)] if a.is_dir else [a.path]
    return out


@st.cache_data(ttl=300, show_spinner=False)
def mlflow_artifact_file(run_id: str, path: str) -> str:
    import mlflow
    mlflow.set_tracking_uri(project()[0]["mlflow"]["tracking_uri"])
    return mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=path)


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_mlflow_ui() -> int:
    cfg = project()[0]
    port = cfg["mlflow"].get("ui_port", 5000)
    if not port_open(port):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", cfg["mlflow"]["tracking_uri"],
                          "--port", str(port)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=flags)
    return port


# ------------------------------------------------------------------ Git et DVC
def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=ROOT,
                              encoding="utf-8").stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


@st.cache_data(ttl=30, show_spinner=False)
def git_info() -> dict:
    url = _git("remote", "get-url", "origin")
    url = url[:-4] if url.endswith(".git") else url
    tags = {}
    for line in _git("tag", "--format=%(refname:short) %(*objectname:short)%(objectname:short)").splitlines():
        name, sha = line.split()
        tags[name] = _git("rev-parse", "--short", f"{name}^{{commit}}") or sha
    log = [ln.split("\x1f") for ln in _git("log", "-12", "--format=%h\x1f%ad\x1f%s", "--date=short").splitlines()]
    return {"commit": _git("rev-parse", "--short", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--", "src", "configs", "dvc.yaml", "dvc.lock")),
            "url": url, "tags": tags, "log": pd.DataFrame(log, columns=["commit", "date", "message"])}


def _norm(path: str) -> str:
    p = path.replace("\\", "/").rstrip("/")
    return str(Path(p).parent).replace("\\", "/") if "${item" in p else p


@st.cache_data(show_spinner=False)
def dvc_graph() -> dict:
    """Étapes de dvc.yaml (la matrice d'entraînement regroupée en un nœud), leurs sorties et les liens."""
    spec = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    stages = {}
    for name, st_ in spec.items():
        outs = []
        for key in ("outs", "metrics", "plots"):
            for o in st_.get(key, []):
                outs.append(_norm(next(iter(o)) if isinstance(o, dict) else o))
        deps = [_norm(d) for d in st_.get("deps", [])]
        T = project()[0]["train"]
        n = len(T["variants"]) * len(T["seeds"]) if "matrix" in st_ else 1    # matrice variante × graine
        stages[name] = {"deps": deps, "outs": outs, "n": n}
    edges = set()
    for a, sa in stages.items():
        for b, sb in stages.items():
            if a != b and any(d == o or d.startswith(o + "/") or o.startswith(d + "/")
                              for o in sa["outs"] for d in sb["deps"]):
                edges.add((a, b))
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8")).get("stages", {})
    return {"stages": stages, "edges": sorted(edges), "lock": lock}
