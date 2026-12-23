"""Interface de démonstration (T6) : client de l'API d'inférence, aucun modèle chargé ici.

  streamlit run ui/app.py      (variables : API_URL, par défaut http://localhost:8000 ; PUBLIC_LINKS en JSON)
"""
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
LINKS = json.loads(os.environ.get("PUBLIC_LINKS", json.dumps({
    "API (docs)": "http://localhost:8000/docs", "Grafana": "http://localhost:3000",
    "Prometheus": "http://localhost:9090", "MLflow": "http://localhost:5000"})))
EX = Path(__file__).parent / "examples"

st.set_page_config(page_title="Projet 7 — stress hydrique (API)", layout="wide")


def call(method: str, path: str, **kw):
    try:
        r = requests.request(method, API + path, timeout=30, **kw)
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, r.text
    except requests.RequestException as e:
        return None, str(e)


def darken(npz: bytes, f: float) -> bytes:
    z = np.load(io.BytesIO(npz))
    d = {k: z[k] for k in z.files}
    d["bands"] = np.clip(np.rint(d["bands"].astype(np.float32) * f), 0, 65535).astype(np.uint16)
    buf = io.BytesIO()
    np.savez_compressed(buf, **d)
    return buf.getvalue()


def rgb(npz: bytes) -> np.ndarray:
    z = np.load(io.BytesIO(npz))
    names = [str(b) for b in z["band_names"]]
    img = np.stack([z["bands"][names.index(b)] for b in ("red", "green", "blue")], -1).astype(np.float32)
    return np.clip(img / 2500.0, 0, 1)


def heat(m: np.ndarray, size: int = 256) -> np.ndarray:
    """Carte divergente rouge (pousse vers le stress) / bleu (pousse vers « pas de stress »)."""
    v = np.abs(m).max() or 1.0
    x = np.clip(m / v, -1, 1)
    r, g, b = 1 - np.clip(-x, 0, 1), 1 - np.abs(x), 1 - np.clip(x, 0, 1)
    img = np.stack([r, g, b], -1)
    k = size // m.shape[0]
    return np.kron(img, np.ones((k, k, 1)))


# ------------------------------------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.header("Service")
    code, h = call("GET", "/health")
    if code == 200:
        st.success(f"API en ligne — {h['model_version']}")
    else:
        st.error(f"API indisponible ({API}) : {h}")
    for name, url in LINKS.items():
        st.markdown(f"- [{name}]({url})")
    st.caption("Le modèle est chargé par l'API depuis le registre MLflow (alias « champion »).")

st.title("Détection du stress hydrique du blé — Sentinel-2 + météo")
tab_pred, tab_model, tab_flux = st.tabs(["Prédire et expliquer", "Modèle servi", "Flux de production (dérive)"])

# ------------------------------------------------------------------------------------------------ prédiction
with tab_pred:
    examples = json.loads((EX / "examples.json").read_text(encoding="utf-8")) if (EX / "examples.json").exists() else []
    c1, c2 = st.columns([1, 2])
    with c1:
        src = st.radio("Entrées", ["Exemple (saison 2024-25)", "Mes fichiers"], horizontal=True)
        npz = csv = None
        if src.startswith("Exemple") and examples:
            ex = st.selectbox("Exemple", examples, format_func=lambda e: f"{e['nom']} — {e['date']} "
                                                                       f"(étiquette : {e['etiquette']})")
            npz, csv = (EX / f"{ex['nom']}.npz").read_bytes(), (EX / f"{ex['nom']}.csv").read_bytes()
        else:
            up_i = st.file_uploader("Patch Sentinel-2 (.npz : bands, scl, band_names)", type=["npz"])
            up_m = st.file_uploader("Série météo journalière (.csv : date + 9 variables NASA POWER)", type=["csv"])
            npz = up_i.getvalue() if up_i else None
            csv = up_m.getvalue() if up_m else None
        no_img = st.checkbox("Retirer l'image (modalité absente)")
        no_met = st.checkbox("Retirer la météo (modalité absente)")
        f = st.slider("Luminosité de l'image (dérive simulée)", 0.3, 1.0, 1.0, 0.05)
        date = st.text_input("Date de l'image (AAAA-MM-JJ, facultative)", "")
    files = {}
    if npz is not None and not no_img:
        files["image"] = ("patch.npz", darken(npz, f) if f < 1 else npz, "application/octet-stream")
    if csv is not None and not no_met:
        files["meteo"] = ("meteo.csv", csv, "text/csv")
    data = {"date": date} if date else None
    with c2:
        if "image" in files:
            st.image(rgb(files["image"][1]), caption="Aperçu RVB du patch (64 × 64 px, 10 m)", width=220)
        b1, b2 = st.columns(2)
        do_pred, do_exp = b1.button("Prédire", type="primary"), b2.button("Prédire et expliquer")
    if do_pred or do_exp:
        code, out = call("POST", "/explain" if do_exp else "/predict", files=files, data=data)
        if code != 200:
            st.error(f"Erreur {code} : {out}")
        else:
            p = out["prediction"] if do_exp else out
            st.session_state["last_id"] = p["request_id"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Prédiction", p["prediction"].replace("_", " "))
            k2.metric("Confiance", f"{100 * p['confidence']:.0f} %")
            k3.metric("Mode", p["mode"])
            k4.metric("Latence", f"{p['latency_ms']:.0f} ms")
            st.caption(f"P(stress) = {p['probability_stress']:.3f} — seuil {p['threshold']:.3f} — "
                       f"modalités utilisées : {p['modalities_used']} — manquantes : {p['missing_modalities']} — "
                       f"{p['model_version']}")
            for w in p["warnings"]:
                st.warning(w)
            if do_exp:
                ex = out["explanation"]
                m = ex["modalities"]
                e1, e2, e3 = st.columns(3)
                with e1:
                    st.subheader("Contribution des modalités")
                    if "phi_image" in m:
                        st.bar_chart(pd.DataFrame({"Shapley (logit)": [m["phi_image"], m["phi_meteo"],
                                                                       m["interaction"]]},
                                                  index=["image", "météo", "interaction"]))
                    st.write(f"Part image {100 * m['part_image']:.0f} % — météo {100 * m['part_meteo']:.0f} %")
                if "meteo" in ex:
                    with e2:
                        st.subheader("Météo : variables")
                        st.bar_chart(pd.Series(ex["meteo"]["variables"], name="effet (logit)"))
                        st.caption("Effet = logit complet − logit avec la variable remplacée par la moyenne du train")
                        st.bar_chart(pd.DataFrame(ex["meteo"]["fenetres"]).set_index("jours"))
                if "image" in ex:
                    with e3:
                        st.subheader("Image : canaux et zones")
                        st.bar_chart(pd.Series(ex["image"]["canaux"], name="effet (logit)"))
                        st.image(heat(np.array(ex["image"]["carte_occlusion"])), width=220,
                                 caption="Occlusion 8 × 8 px : rouge = pousse vers le stress, bleu = l'inverse")
    if st.session_state.get("last_id"):
        st.divider()
        st.write("Étiquette observée sur le terrain (suivi de la performance réelle) :")
        f1, f2 = st.columns(2)
        for col, lab, txt in ((f1, 1, "stress"), (f2, 0, "pas de stress")):
            if col.button(f"Envoyer « {txt} »"):
                code, _ = call("POST", "/feedback", json={"request_id": st.session_state["last_id"], "label": lab})
                st.toast("Étiquette enregistrée" if code == 200 else f"Erreur {code}")

# ------------------------------------------------------------------------------------------------ modèle
with tab_model:
    code, info = call("GET", "/model-info")
    if code == 200:
        st.write(f"**{info['name']} v{info['version']}** (alias {info['alias']}) — enregistré le "
                 f"{info['registered_at']} — paquet du {info['packaged_at']} — commit `{info['git_commit'][:10]}`")
        st.write("Version des données (DVC) :", info["data_version"])
        rows = [{"mode": r, "seuil": v["threshold"], "température": v["temperature"],
                 "AUC-PR test": round(v["test"]["auprc"], 3), "rappel test": round(v["test"]["recall"], 3),
                 "précision test": round(v["test"]["precision"], 3)} for r, v in info["modes"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(f"Seuil choisi sur la validation : {info['threshold_policy']}")
        code, card = call("GET", "/model-card")
        with st.expander("Fiche du modèle (model card)"):
            st.markdown(card if isinstance(card, str) else json.dumps(card))
    else:
        st.error(info)

# ------------------------------------------------------------------------------------------------ flux
with tab_flux:
    st.write("Envoie un flux de requêtes par périodes (en-tête X-Period) à partir des exemples, avec un "
             "assombrissement progressif des images : la détection s'affiche dans Grafana (tableau « Projet 7 »).")
    n_per = st.slider("Périodes", 2, 12, 8)
    per_size = st.slider("Requêtes par période", 20, 60, 40, 10)
    start = st.slider("Début de la dérive (période)", 0, 11, 3)
    step = st.slider("Assombrissement par période", 0.05, 0.2, 0.1, 0.05)
    if st.button("Lancer le flux") and examples:
        run = time.strftime("%H%M%S")
        bar = st.progress(0.0)
        rng = np.random.default_rng(0)
        usable = [e for e in examples if e["etiquette"] != "inconnue"]
        for k in range(n_per):
            fk = 1.0 if k < start else max(1 - step * (k - start + 1), 0.3)
            for _ in range(per_size):
                e = usable[rng.integers(len(usable))]
                fl = {"image": ("p.npz", darken((EX / f"{e['nom']}.npz").read_bytes(), fk), "application/octet-stream"),
                      "meteo": ("m.csv", (EX / f"{e['nom']}.csv").read_bytes(), "text/csv")}
                call("POST", "/predict", files=fl, headers={"X-Period": f"ui{run}-P{k:02d}"})
            bar.progress((k + 1) / n_per, text=f"période {k + 1}/{n_per} (luminosité {fk:.2f})")
        st.success("Flux envoyé : voir Grafana (les alertes de dérive image apparaissent après 2 périodes).")
