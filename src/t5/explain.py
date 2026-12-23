"""T5, partie E : explicabilité.

E.1 Contribution des modalités (toutes les fusions, 5 graines, test) :
    - valeurs de Shapley EXACTES au niveau des modalités, sur le logit de stress, à partir des 4 combinaisons
      {∅, image, météo, image + météo} (modalité absente = jeton appris, comme à l'inférence sans image) ;
      terme d'interaction f(IM) − f(I) − f(M) + f(∅) ;
    - projection EMAP (Hessel et Lee, 2020) : f̂(i, m) = E_m' f(i, m') + E_i' f(i', m) − E f ; si l'AUC-PR de f̂
      égale celle de f, le modèle se comporte comme une somme de contributions indépendantes ;
    - répartition par classe et par justesse de la prédiction.
E.2 À l'intérieur de chaque modalité (modèle expliqué : t5.explain.variant, graine 42) :
    - image : Integrated Gradients (référence = moyenne du train, soit 0 après normalisation), Grad-CAM (dernier
      bloc convolutif), occlusion de carrés ; importance des bandes ;
    - météo : Integrated Gradients (carte jours × variables), occlusion de fenêtres de 5 jours, importance par
      permutation de chaque variable (et de chaque bande).
E.3 Évaluation des explications :
    - fidélité : courbes de suppression / insertion (pixels ou cases jour × variable classés par importance,
      contre un ordre aléatoire) ;
    - cohérence : randomisation en cascade des poids (Adebayo et al., 2018), corrélation de Spearman entre les
      cartes du modèle entraîné et celles du modèle détruit.
Galerie : exemples bien et mal classés, explications des deux modalités côte à côte.

Usage :
    python -m src.t5.explain --config configs/params.yaml
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from src.common import get_logger, load_config
from src.t5.common import MULTI, auprc, batches, final_path, load_model, out_dir, run_model, write_json

log = get_logger("t5.explain")
TRAPZ = getattr(np, "trapezoid", None) or np.trapz
NAMES = {"late": "Fusion tardive", "concat": "Concaténation", "gmu": "GMU"}


# ----------------------------------------------------------------------------- E.1 Shapley et EMAP
@torch.no_grad()
def shapley(model, b: dict) -> pd.DataFrame:
    f = {}
    for key, drop in {"IM": (), "I": ("meteo",), "M": ("image",), "0": ("image", "meteo")}.items():
        f[key] = run_model(model, [b], drop=drop)["logit"]
    phi_i = 0.5 * ((f["I"] - f["0"]) + (f["IM"] - f["M"]))
    phi_m = 0.5 * ((f["M"] - f["0"]) + (f["IM"] - f["I"]))
    return pd.DataFrame({"f_full": f["IM"], "f_vide": f["0"], "phi_image": phi_i, "phi_meteo": phi_m,
                         "interaction": f["IM"] - f["I"] - f["M"] + f["0"]})


@torch.no_grad()
def pair_logits(model, b: dict) -> np.ndarray:
    """F[i, j] = logit du modèle pour (image de i, météo de j), toutes les paires du jeu."""
    model.eval()
    eI = model.encoders["image"](b["inputs"]["image"])
    eM = model.encoders["meteo"](b["inputs"]["meteo"], b["lengths"])
    n = len(eI)
    out = np.zeros((n, n), np.float32)
    for i in range(n):
        ei = eI[i:i + 1].expand(n, -1)
        if model.fusion.late:
            p = 0.5 * (torch.sigmoid(model.heads["image"](ei)) + torch.sigmoid(model.heads["meteo"](eM)))
            p = p.clamp(1e-6, 1 - 1e-6)
            out[i] = torch.log(p / (1 - p)).numpy()
        else:
            h, _ = model.fusion({"image": ei, "meteo": eM})
            out[i] = model.head(h).numpy()
    return out


def emap(Fm: np.ndarray) -> np.ndarray:
    return Fm.mean(1) + Fm.mean(0) - Fm.mean()


# ----------------------------------------------------------------------------- E.2 attributions
def _forward(model, img, met, lengths, mask):
    return model({"image": img, "meteo": met}, mask, lengths)["logit"]


def integrated_gradients(model, b: dict, modality: str, steps: int) -> np.ndarray:
    """IG du logit de stress par rapport aux entrées d'une modalité (référence = 0 = moyenne du train).
    Image : seules les bandes sont attribuées (le canal masque des pixels clairs reste fixe)."""
    model.eval()
    img, met, L, mask = b["inputs"]["image"], b["inputs"]["meteo"], b["lengths"], b["mask"]
    n = len(img)
    alphas = torch.linspace(1.0 / steps, 1.0, steps)
    out = []
    for i in range(n):
        x = (img if modality == "image" else met)[i]
        target = x[:-1] if modality == "image" else x
        path = alphas.view(-1, *[1] * target.dim()) * target.unsqueeze(0)
        path.requires_grad_(True)
        if modality == "image":
            full = torch.cat([path, x[-1:].unsqueeze(0).expand(steps, -1, -1, -1)], 1)
            logit = _forward(model, full, met[i:i + 1].expand(steps, -1, -1), L[i:i + 1].expand(steps),
                             {k: v[i:i + 1].expand(steps) for k, v in mask.items()})
        else:
            logit = _forward(model, img[i:i + 1].expand(steps, -1, -1, -1), path, L[i:i + 1].expand(steps),
                             {k: v[i:i + 1].expand(steps) for k, v in mask.items()})
        g, = torch.autograd.grad(logit.sum(), path)
        out.append((target * g.mean(0)).detach().numpy())
    return np.stack(out)                                      # image [N, C, H, W] ; météo [N, T, F]


def grad_cam(model, b: dict) -> np.ndarray:
    model.eval()
    store = {}
    layer = model.encoders["image"].b3
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        logit = model(b["inputs"], b["mask"], b["lengths"])["logit"]
        g, = torch.autograd.grad(logit.sum(), store["a"])
    finally:
        h.remove()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=b["inputs"]["image"].shape[-2:], mode="bilinear", align_corners=False)
    return cam[:, 0].detach().numpy()


@torch.no_grad()
def occlusion_image(model, b: dict, patch: int) -> np.ndarray:
    base = run_model(model, [b])["logit"]
    H = b["inputs"]["image"].shape[-1]
    out = np.zeros((len(base), H, H), np.float32)
    for r in range(0, H, patch):
        for c in range(0, H, patch):
            bb = _clone(b)
            bb["inputs"]["image"][:, :-1, r:r + patch, c:c + patch] = 0
            out[:, r:r + patch, c:c + patch] = (base - run_model(model, [bb])["logit"])[:, None, None]
    return out


@torch.no_grad()
def occlusion_meteo(model, b: dict, window: int) -> np.ndarray:
    base = run_model(model, [b])["logit"]
    T = b["inputs"]["meteo"].shape[1]
    out = np.zeros((len(base), T), np.float32)
    for t in range(0, T, window):
        bb = _clone(b)
        bb["inputs"]["meteo"][:, t:t + window] = 0
        out[:, t:t + window] = (base - run_model(model, [bb])["logit"])[:, None]
    return out


@torch.no_grad()
def permutation_importance(model, b: dict, y: np.ndarray, repeats: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ref = auprc(y, run_model(model, [b])["p"])
    res = {}
    for mod, dim in (("image", 1), ("meteo", 2)):
        n_feat = b["inputs"][mod].shape[dim] - (1 if mod == "image" else 0)
        for k in range(n_feat):
            drops = []
            for _ in range(repeats):
                bb = _clone(b)
                perm = torch.from_numpy(rng.permutation(len(y)))
                if mod == "image":
                    bb["inputs"]["image"][:, k] = bb["inputs"]["image"][perm, k]
                else:
                    bb["inputs"]["meteo"][:, :, k] = bb["inputs"]["meteo"][perm, :, k]
                drops.append(ref - auprc(y, run_model(model, [bb])["p"]))
            res[(mod, k)] = (float(np.mean(drops)), float(np.std(drops)))
    return res


def _clone(b: dict) -> dict:
    return {**b, "inputs": {k: v.clone() for k, v in b["inputs"].items()},
            "mask": {k: v.clone() for k, v in b["mask"].items()}, "lengths": b["lengths"].clone()}


# ----------------------------------------------------------------------------- E.3 fidélité
@torch.no_grad()
def deletion_insertion(model, b: dict, ranks: np.ndarray, modality: str, steps: int, insertion: bool) -> np.ndarray:
    """Probabilité moyenne de la classe prédite au départ, en supprimant (ou insérant) les éléments par ordre
    d'importance. `ranks` : [N, K] indices d'éléments (pixels ou cases jour×variable), plus important d'abord."""
    p0 = run_model(model, [b])["p"]
    cls = (p0 >= 0.5).astype(int)
    N, K = ranks.shape
    curve = []
    for s in range(steps + 1):
        k = int(round(K * s / steps))
        bb = _clone(b)
        x = bb["inputs"][modality]
        flat = x[:, :-1].reshape(N, x.shape[1] - 1, -1) if modality == "image" else x.reshape(N, -1)
        keep = torch.zeros(N, K, dtype=torch.bool)
        for i in range(N):
            keep[i, torch.from_numpy(ranks[i, :k])] = True
        sel = keep if insertion else ~keep                     # éléments conservés
        if modality == "image":
            flat = flat * sel[:, None, :].float()
            x[:, :-1] = flat.reshape_as(x[:, :-1])
        else:
            x.copy_((flat * sel.float()).reshape_as(x))
        p = run_model(model, [bb])["p"]
        curve.append(float(np.mean(np.where(cls == 1, p, 1 - p))))
    return np.array(curve)


def rank_from(attr: np.ndarray) -> np.ndarray:
    return np.argsort(-attr.reshape(len(attr), -1), axis=1)


# ----------------------------------------------------------------------------- E.3 cohérence
CASCADE = ["head", "fusion", "aux", "encoders.meteo", "encoders.image.proj", "encoders.image.b3",
           "encoders.image.b2", "encoders.image.b1"]


def randomize(model, prefix: str, seed: int) -> None:
    torch.manual_seed(seed)
    for name, mod in model.named_modules():
        if (name == prefix or name.startswith(prefix + ".")) and hasattr(mod, "reset_parameters"):
            mod.reset_parameters()


def sanity(model, b: dict, steps: int, sub: int = 30) -> pd.DataFrame:
    bs = {**b, "inputs": {k: v[:sub] for k, v in b["inputs"].items()}, "mask": {k: v[:sub] for k, v in b["mask"].items()},
          "lengths": b["lengths"][:sub], "y": b["y"][:sub]}
    ref = {"IG image": np.abs(integrated_gradients(model, bs, "image", steps)).sum(1),
           "Grad-CAM": grad_cam(model, bs), "IG météo": np.abs(integrated_gradients(model, bs, "meteo", steps))}
    m = copy.deepcopy(model)
    rows = []
    for depth, layer in enumerate(CASCADE):
        if not any(n == layer or n.startswith(layer + ".") for n, _ in m.named_modules()):
            continue
        randomize(m, layer, seed=depth)
        cur = {"IG image": np.abs(integrated_gradients(m, bs, "image", steps)).sum(1), "Grad-CAM": grad_cam(m, bs),
               "IG météo": np.abs(integrated_gradients(m, bs, "meteo", steps))}
        for k in ref:
            rhos = [spearmanr(ref[k][i].ravel(), cur[k][i].ravel())[0] for i in range(len(ref[k]))]
            rows.append({"couche_randomisee_jusqua": layer, "methode": k, "spearman": float(np.nanmean(rhos))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- principal
def main(config_path: str) -> None:
    cfg = load_config(config_path)
    X = cfg["t5"]["explain"]
    out = out_dir(cfg, "xai")
    torch.set_num_threads(cfg["train"].get("num_threads", 4))
    ds, bl = batches(cfg, "test", ("image", "meteo"), batch_size=1024)
    b = bl[0]
    y = ds.items.label.to_numpy()

    # E.1 -----------------------------------------------------------------
    sh_rows, em_rows = [], []
    for v in MULTI:
        for s in cfg["t5"]["seeds"]:
            model, ck = load_model(final_path(cfg, v, s))
            d = shapley(model, b)
            d["variant"], d["seed"], d["y"] = v, s, y
            d["correct"] = ((1 / (1 + np.exp(-d.f_full)) >= ck["threshold"]).astype(int) == y)
            d["sample_id"] = ds.items.sample_id.values
            sh_rows.append(d)
            Fm = pair_logits(model, b)
            diag = np.diag(Fm)
            proj = emap(Fm)
            resid = Fm - (Fm.mean(1, keepdims=True) + Fm.mean(0, keepdims=True) - Fm.mean())
            em_rows.append({"variant": v, "seed": s, "auprc_modele": auprc(y, diag), "auprc_emap": auprc(y, proj),
                            "r2_additif": float(1 - resid.var() / Fm.var())})
    sh = pd.concat(sh_rows, ignore_index=True)
    sh.to_csv(out / "shapley.csv", index=False)
    em = pd.DataFrame(em_rows)
    em.to_csv(out / "emap.csv", index=False)

    # E.2 / E.3 sur le modèle expliqué -----------------------------------
    v, s0 = X["variant"], cfg["t5"]["seeds"][0]
    model, ck = load_model(final_path(cfg, v, s0))
    log.info("Attributions : %s graine %d", v, s0)
    ig_img = integrated_gradients(model, b, "image", X["ig_steps"])          # [N, C, H, W]
    ig_met = integrated_gradients(model, b, "meteo", X["ig_steps"])          # [N, T, F]
    cam = grad_cam(model, b)
    occ_img = occlusion_image(model, b, X["occlusion_patch"])
    occ_met = occlusion_meteo(model, b, X["meteo_window"])
    perm = permutation_importance(model, b, y, X["permutation_repeats"], seed=cfg["seed"])
    stats = json.loads((Path(cfg["paths"]["splits_dir"]) / "norm_stats.json").read_text())
    channels, feats = stats["image"]["channels"], stats["meteo"]["features"]

    rng = np.random.default_rng(0)
    N = len(y)
    pix_ig = np.abs(ig_img).sum(1)
    curves = {}
    for name, r in {"IG": rank_from(pix_ig), "Grad-CAM": rank_from(cam), "occlusion": rank_from(occ_img),
                    "aléatoire": np.stack([rng.permutation(pix_ig[0].size) for _ in range(N)])}.items():
        curves[("image", "suppression", name)] = deletion_insertion(model, b, r, "image", X["deletion_steps"], False)
        curves[("image", "insertion", name)] = deletion_insertion(model, b, r, "image", X["deletion_steps"], True)
    for name, r in {"IG": rank_from(np.abs(ig_met)),
                    "occlusion": rank_from(np.repeat(occ_met[:, :, None], ig_met.shape[2], 2)),
                    "aléatoire": np.stack([rng.permutation(ig_met[0].size) for _ in range(N)])}.items():
        curves[("meteo", "suppression", name)] = deletion_insertion(model, b, r, "meteo", X["deletion_steps"], False)
        curves[("meteo", "insertion", name)] = deletion_insertion(model, b, r, "meteo", X["deletion_steps"], True)
    fid = pd.DataFrame([{"modalite": k[0], "courbe": k[1], "ordre": k[2], "aire": float(TRAPZ(c, dx=1 / (len(c) - 1))),
                         **{f"f{i}": float(x) for i, x in enumerate(c)}} for k, c in curves.items()])
    fid.to_csv(out / "fidelity.csv", index=False)
    log.info("Sanity check (randomisation en cascade)")
    san = sanity(model, b, X["ig_steps"])
    san.to_csv(out / "sanity.csv", index=False)

    imp = {"bandes_ig": dict(zip(channels, np.abs(ig_img).sum((2, 3)).mean(0).round(4).tolist())),
           "variables_ig": dict(zip(feats, np.abs(ig_met).sum(1).mean(0).round(4).tolist())),
           "jours_ig": np.abs(ig_met).sum(2).mean(0).round(4).tolist(),
           "permutation": {f"{m}:{(channels if m == 'image' else feats)[k]}": {"baisse_auprc": a, "std": sd}
                           for (m, k), (a, sd) in perm.items()},
           "occlusion_meteo_par_jour": np.abs(occ_met).mean(0).round(4).tolist()}
    write_json(out / "importance.json", imp)
    gal = _gallery(cfg, ds, b, model, ck, ig_img, ig_met, cam, sh[(sh.variant == v) & (sh.seed == s0)], channels,
                   feats, out, X["n_gallery"])
    _plots(sh, em, fid, san, imp, perm, channels, feats, out)
    _write_md(cfg, sh, em, fid, san, imp, gal, out, v, s0)
    log.info("XAI : %s", out / "xai.md")


# ----------------------------------------------------------------------------- figures
def _plots(sh, em, fid, san, imp, perm, channels, feats, out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    agg = sh.groupby(["variant", "y"])[["phi_image", "phi_meteo", "interaction"]].apply(lambda d: d.abs().mean())
    for ax, v in zip(axes, MULTI):
        a = agg.loc[v].reindex([0, 1])      # classe absente (test réduit de la CI) : barres vides, pas d'erreur
        x = np.arange(3)
        ax.bar(x - 0.2, a.loc[0], 0.4, label="non-stress")
        ax.bar(x + 0.2, a.loc[1], 0.4, label="stress")
        ax.set_xticks(x, ["|φ image|", "|φ météo|", "|interaction|"])
        ax.set_title(NAMES[v])
    axes[0].set_ylabel("moyenne (logit), test, 5 graines")
    axes[0].legend(fontsize=8)
    fig.suptitle("Valeurs de Shapley des modalités, par classe")
    fig.tight_layout()
    fig.savefig(out / "shapley.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, mod in zip(axes, ["image", "meteo"]):
        for _, r in fid[(fid.modalite == mod)].iterrows():
            c = [r[f"f{i}"] for i in range(len([k for k in r.index if k.startswith("f") and k[1:].isdigit()]))]
            ax.plot(np.linspace(0, 1, len(c)), c, ls="-" if r.courbe == "suppression" else "--",
                    label=f"{r.courbe} — {r.ordre} (aire {r.aire:.2f})")
        ax.set(title=f"Fidélité — {'image (pixels)' if mod == 'image' else 'météo (cases jour × variable)'}",
               xlabel="part des éléments supprimés / insérés", ylabel="proba. de la classe prédite")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "fidelity.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for k, g in san.groupby("methode", sort=False):
        ax.plot(range(len(g)), g.spearman, "o-", label=k)
    ax.set_xticks(range(len(g)), [c.replace("encoders.", "enc.") for c in g.couche_randomisee_jusqua], rotation=30,
                  ha="right", fontsize=7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(ylabel="Spearman avec le modèle entraîné", title="Sanity check : randomisation en cascade des poids")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sanity.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    axes[0].bar(channels, list(imp["bandes_ig"].values()))
    axes[0].set_title("Image : |IG| moyen par canal")
    axes[0].tick_params(axis="x", rotation=45, labelsize=7)
    axes[1].bar(feats, list(imp["variables_ig"].values()), color="tab:orange")
    axes[1].set_title("Météo : |IG| moyen par variable")
    axes[1].tick_params(axis="x", rotation=45, labelsize=7)
    days = np.arange(-len(imp["jours_ig"]), 0)
    axes[2].bar(days, imp["jours_ig"], color="tab:green")
    axes[2].set(title="Météo : |IG| moyen par jour", xlabel="jour (relatif à l'image)")
    fig.tight_layout()
    fig.savefig(out / "importance.png", dpi=130)
    plt.close(fig)

    keys = list(perm)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    labels = [f"{'img' if m == 'image' else 'mét'}:{(channels if m == 'image' else feats)[k]}" for m, k in keys]
    ax.bar(labels, [perm[k][0] for k in keys], yerr=[perm[k][1] for k in keys],
           color=["tab:blue" if m == "image" else "tab:orange" for m, _ in keys], capsize=2)
    ax.tick_params(axis="x", rotation=60, labelsize=7)
    ax.set(ylabel="baisse d'AUC-PR (test)", title="Importance par permutation")
    fig.tight_layout()
    fig.savefig(out / "permutation.png", dpi=130)
    plt.close(fig)


def _gallery(cfg, ds, b, model, ck, ig_img, ig_met, cam, sh, channels, feats, out, n: int) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = 1 / (1 + np.exp(-sh.f_full.to_numpy()))
    y = ds.items.label.to_numpy()
    yhat = (p >= ck["threshold"]).astype(int)
    gate = run_model(model, [b])["gate"]
    kinds = {"VP": (y == 1) & (yhat == 1), "VN": (y == 0) & (yhat == 0), "FN": (y == 1) & (yhat == 0),
             "FP": (y == 0) & (yhat == 1)}
    per = max(1, n // 4)
    picks = []
    for k, m in kinds.items():
        idx = np.where(m)[0]
        conf = np.abs(p[idx] - ck["threshold"])
        picks += [(k, i) for i in idx[np.argsort(-conf)][:per]]
    rows = []
    fig, axes = plt.subplots(len(picks), 5, figsize=(16, 2.7 * len(picks)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 2.6]})
    rain = feats.index("PRECTOTCORR")
    for r, (k, i) in enumerate(picks):
        item = ds.items.iloc[i]
        with np.load(Path(cfg["paths"]["processed_samples"]) / item.sample_file) as z:
            raw, valid, met_raw = z["image"], z["valid"], z["meteo"]
        rgb = np.stack([raw[channels.index(c)] for c in ("red", "green", "blue")], -1)
        rgb = np.clip(rgb / np.percentile(rgb[valid] if valid.any() else rgb, 98), 0, 1)
        ndvi = raw[channels.index("ndvi")]
        a = axes[r]
        a[0].imshow(rgb)
        a[0].set_title(f"{k} · {item.site_id} {item.date}\ny={y[i]}  p={p[i]:.2f}  porte image={gate[i]:.2f}"
                       if gate is not None else f"{k} y={y[i]} p={p[i]:.2f}", fontsize=7)
        a[1].imshow(ndvi, cmap="RdYlGn", vmin=0, vmax=0.9)
        a[1].set_title(f"NDVI (moy. {ndvi[valid].mean():.2f})" if valid.any() else "NDVI", fontsize=7)
        sig = ig_img[i].sum(0)
        lim = np.abs(sig).max() + 1e-9
        a[2].imshow(sig, cmap="bwr", vmin=-lim, vmax=lim)
        a[2].set_title("IG image (rouge = vers stress)", fontsize=7)
        a[3].imshow(rgb)
        a[3].imshow(cam[i], cmap="jet", alpha=0.45)
        a[3].set_title("Grad-CAM", fontsize=7)
        lim = np.abs(ig_met[i]).max() + 1e-9
        a[4].imshow(ig_met[i].T, cmap="bwr", vmin=-lim, vmax=lim, aspect="auto")
        a[4].set_yticks(range(len(feats)), feats, fontsize=6)
        a[4].set_xticks([0, 9, 19, 29], ["t-30", "t-21", "t-11", "t-1"], fontsize=6)
        tw = a[4].twinx()
        tw.plot(met_raw[:, rain], color="k", lw=1)
        tw.set_ylabel("pluie (mm/j)", fontsize=6)
        tw.tick_params(labelsize=6)
        srow = sh.iloc[i]
        a[4].set_title(f"IG météo (jours × variables) · Shapley : φ image {srow.phi_image:+.2f}, φ météo "
                       f"{srow.phi_meteo:+.2f}, interaction {srow.interaction:+.2f} · pluie 30 j "
                       f"{item.rain_window_mm:.0f} mm, NDMI {item.ndmi_mean:.2f} (seuil {item.ndmi_threshold:.2f})",
                       fontsize=7)
        for ax in a[:4]:
            ax.axis("off")
        rows.append({"type": k, "sample_id": item.sample_id, "y": int(y[i]), "p": float(p[i]),
                     "gate_image": None if gate is None else float(gate[i]), "phi_image": float(srow.phi_image),
                     "phi_meteo": float(srow.phi_meteo), "interaction": float(srow.interaction),
                     "pluie_30j_mm": float(item.rain_window_mm), "ndmi": float(item.ndmi_mean),
                     "seuil_ndmi": float(item.ndmi_threshold), "ndvi": float(ndvi[valid].mean()) if valid.any() else None})
    fig.tight_layout()
    fig.savefig(out / "gallery.png", dpi=110)
    plt.close(fig)
    g = pd.DataFrame(rows)
    g.to_csv(out / "gallery.csv", index=False)
    return g


def _write_md(cfg, sh, em, fid, san, imp, gal, out, v, s0) -> None:
    agg = sh.groupby("variant").apply(lambda d: pd.Series({
        "|φ image|": d.phi_image.abs().mean(), "|φ météo|": d.phi_meteo.abs().mean(),
        "|interaction|": d.interaction.abs().mean(),
        "part météo %": 100 * d.phi_meteo.abs().mean() / (d.phi_image.abs().mean() + d.phi_meteo.abs().mean()),
        "φ image (stress)": d[d.y == 1].phi_image.mean(), "φ météo (stress)": d[d.y == 1].phi_meteo.mean(),
        "φ image (non-stress)": d[d.y == 0].phi_image.mean(), "φ météo (non-stress)": d[d.y == 0].phi_meteo.mean(),
        "part météo % (erreurs)": 100 * d[~d.correct].phi_meteo.abs().mean() /
        (d[~d.correct].phi_image.abs().mean() + d[~d.correct].phi_meteo.abs().mean())})).round(3)
    g = em.groupby("variant")
    e = pd.DataFrame({c: g[c].mean().map("{:.3f}".format) + " ± " + g[c].std().fillna(0).map("{:.3f}".format)
                      for c in ("auprc_modele", "auprc_emap", "r2_additif")})
    L = ["# T5 — Explicabilité\n", f"## E.1 Contribution des modalités (Shapley exact, logit de stress, test, {len(cfg['t5']['seeds'])} graines)\n",
         agg.to_markdown(), "\n## E.1 Interactions : projection EMAP (Hessel et Lee, 2020)\n", e.to_markdown(),
         "\n`r2_additif` : part de la variance des logits f(image i, météo j) expliquée par une somme de deux "
         "fonctions (une par modalité). Proche de 1 et AUC-PR EMAP ≈ AUC-PR du modèle : pas d'interaction utile.\n",
         f"\n## E.2 Importance à l'intérieur des modalités ({v}, graine {s0})\n",
         "| Canal image | |IG| moyen |", "|---|---|"]
    L += [f"| {k} | {x:.4f} |" for k, x in sorted(imp["bandes_ig"].items(), key=lambda t: -t[1])]
    L += ["\n| Variable météo | |IG| moyen |", "|---|---|"]
    L += [f"| {k} | {x:.4f} |" for k, x in sorted(imp["variables_ig"].items(), key=lambda t: -t[1])]
    L += ["\n| Permutation (baisse d'AUC-PR) | moyenne | é.-t. |", "|---|---|---|"]
    L += [f"| {k} | {d['baisse_auprc']:+.4f} | {d['std']:.4f} |"
          for k, d in sorted(imp["permutation"].items(), key=lambda t: -t[1]["baisse_auprc"])]
    L += ["\n## E.3 Fidélité (aire sous la courbe ; suppression : plus bas = plus fidèle, insertion : plus haut)\n",
          fid.pivot_table(index=["modalite", "ordre"], columns="courbe", values="aire").round(3).to_markdown(),
          "\n## E.3 Cohérence : randomisation en cascade (Spearman avec le modèle entraîné)\n",
          san.pivot_table(index="couche_randomisee_jusqua", columns="methode", values="spearman", sort=False)
          .round(3).to_markdown(), "\n## Galerie\n", gal.round(3).to_markdown(index=False)]
    (out / "xai.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    main(ap.parse_args().config)
