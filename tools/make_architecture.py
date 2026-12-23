"""Schéma d'architecture du système complet (docs/architecture.png).

collecte -> DataOps (DVC) -> entraînement / évaluation (MLflow) -> registre -> API -> monitoring -> réentraînement
Usage : python tools/make_architecture.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

C = {"collecte": "#e8f1fb", "dataops": "#e9f6ec", "train": "#fff4e0", "registre": "#f3e8fb", "service": "#fde9ea",
     "monitor": "#eaf4f4"}
E = {"collecte": "#2f6db5", "dataops": "#2e8b47", "train": "#c77c00", "registre": "#7d3fb0", "service": "#c0392b",
     "monitor": "#1f7a7a"}

fig, ax = plt.subplots(figsize=(16, 9.2))
ax.set_xlim(0, 166)
ax.set_ylim(0, 92)
ax.axis("off")


def zone(x, y, w, h, title, key):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=C[key], ec=E[key], lw=1.4))
    ax.text(x + 1, y + h - 1.6, title, fontsize=10.5, weight="bold", color=E[key], va="top")


def box(x, y, w, h, text, key, fs=8.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc="white", ec=E[key],
                                lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)


def arrow(p, q, text="", color="#444", style="-|>", rad=0.0, fs=7.5, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=color, lw=1.2, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 1.2, text, fontsize=fs, ha="center", color=color,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.4))


# ------------------------------------------------------------------ zones
zone(1, 62, 30, 28, "1. Collecte (T1-T2)", "collecte")
box(3, 79, 26, 7, "Sentinel-2 L2A\n(Earth Search STAC, COG)", "collecte")
box(3, 71, 26, 6.5, "NASA POWER\n(météo + humidité du sol)", "collecte")
box(3, 63.5, 26, 6, "ESA WorldCover\n(sélection des parcelles)", "collecte")

zone(35, 62, 44, 28, "2. DataOps : pipeline DVC (T2-T3)", "dataops")
box(37, 79, 19, 7, "ingestion +\nvalidation des données", "dataops")
box(58, 79, 19, 7, "prétraitement\n(réflectance, NDVI)", "dataops")
box(37, 70, 19, 7, "alignement image/météo\n+ label (anti-fuite)", "dataops")
box(58, 70, 19, 7, "découpage par saison\n+ normalisation (train)", "dataops")
box(37, 63.5, 40, 5, "src/preprocessing : mêmes fonctions\nen entraînement et en inférence", "dataops", fs=7.4)

zone(83, 62, 36, 28, "3. Entraînement (T4-T5)", "train")
box(85, 79, 32, 7, "CNN (image) + GRU (météo) -> fusion\nbaselines, concat., tardive, GMU", "train")
box(85, 70.5, 15.5, 7, "Optuna, CV par\nsaison, ablations", "train")
box(101.5, 70.5, 15.5, 7, "robustesse,\nXAI, sélection", "train")
box(85, 63.5, 32, 5, "suivi MLflow (paramètres, métriques)", "train", fs=7.6)

zone(123, 62, 36, 28, "4. Registre MLflow (T5-T6)", "registre")
box(125, 79, 32, 7, "projet7-stress-hydrique\nv1 PyTorch (T5), puis versions ONNX (T6)", "registre")
box(125, 70.5, 32, 7, "alias : champion / challenger /\nprecedent (retour arrière)", "registre")
box(125, 63.5, 32, 5, "version <-> commit Git + données DVC", "registre", fs=7.8)

zone(1, 3, 78, 54, "5. Service (T6)", "service")
box(4, 41, 22, 11, "export ONNX\n+ non-régression\n+ seuils (validation)\n+ référence de dérive", "service")
box(31, 38, 23, 16, "API FastAPI\n/predict  /explain\n/health  /model-info\n/metrics  /feedback\n(ONNX Runtime, sans PyTorch)",
    "service")
box(59, 41, 18, 11, "Interface\nStreamlit\n(client de l'API)", "service")
box(31, 21, 23, 11, "repli si image absente\nou nuageuse : modèle\nmétéo seule (T5, partie D)", "service", fs=7.8)
box(4, 21, 22, 11, "utilisateur : agronome,\nconseiller agricole\n(patch .npz + météo .csv)", "service", fs=7.8)
box(4, 6, 73, 10, "CI/CD GitHub Actions : lint + tests -> pipeline DVC (fumée) -> images api / monitor / ui\n"
    "-> test des images (/health, /predict) -> publication GHCR\n-> release de déploiement (docker compose pull && up)",
    "service", fs=7.6)
box(59, 21, 18, 11, "journal minimisé\n(sans image brute,\nni coordonnées)\nconservé 90 jours", "service", fs=7.6)

zone(83, 3, 76, 54, "6. Monitoring et réentraînement (T6)", "monitor")
box(86, 41, 22, 11, "service monitor\ndérive par période :\nMMD² image, luminosité,\nKS météo, PSI, rappel", "monitor",
    fs=7.8)
box(112, 41, 20, 11, "Prometheus\ncollecte API (/metrics)\n+ monitor ; alertes", "monitor", fs=7.8)
box(136, 41, 20, 11, "Grafana\ntableau « Projet 7 »\n(service + dérive)", "monitor")
box(86, 21, 22, 11, "alerte de dérive\n(2 périodes de suite,\nseuils calibrés sur une\nsaison normale)", "monitor", fs=7.6)
box(112, 21, 20, 11, "réentraînement (DVC)\nnouvelles données ->\nchallenger", "monitor")
box(136, 21, 20, 11, "comparaison au\nchampion sur références\n-> promotion si critères", "monitor", fs=7.8)
box(86, 6, 70, 10, "Promotion : alias « champion » déplacé dans le registre ; l'API vérifie l'alias toutes les 30-60 s\n"
    "et charge la nouvelle version sans redémarrer ; l'ancienne garde l'alias « precedent ».", "monitor", fs=7.8)

# ------------------------------------------------------------------ flèches
arrow((31, 76), (35, 76), color=E["collecte"])
arrow((79, 76), (83, 76), color=E["dataops"])
arrow((119, 76), (123, 76), "enregistre", color=E["train"])
arrow((130, 62), (45, 54.3), "alias champion -> modèle téléchargé par l'API", color=E["registre"])
arrow((57, 63.5), (15, 52), "fonctions partagées", color=E["dataops"], rad=0.1)
arrow((26, 46.5), (31, 46.5), color=E["service"])
arrow((26, 26.5), (31, 40), "requête", color=E["service"])
arrow((59, 46.5), (54, 46.5), "HTTP", color=E["service"])
arrow((42.5, 38), (42.5, 32), color=E["service"])
arrow((50, 38), (63, 32), color=E["service"])
arrow((77, 26.5), (86, 44), "lit", color=E["monitor"])
arrow((108, 46.5), (112, 46.5), color=E["monitor"])
arrow((132, 46.5), (136, 46.5), color=E["monitor"])
arrow((97, 41), (97, 32), color=E["monitor"])
arrow((108, 26.5), (112, 26.5), color=E["monitor"])
arrow((132, 26.5), (136, 26.5), color=E["monitor"])
arrow((156.5, 26.5), (159.5, 63.5), "", color=E["registre"], rad=0.25)
ax.text(162.5, 44, "nouvelle\nversion", fontsize=7.5, color=E["registre"], ha="center")
ax.set_title("Projet 7 — architecture du système complet : de la collecte au réentraînement", fontsize=13,
             weight="bold", pad=6)
out = Path("docs/architecture.png")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(out)
