"""Modèle servi : session ONNX Runtime + configuration embarquée dans le modèle (prétraitement, seuils, calibration).

Comportement face aux modalités manquantes (étudié en T5, partie D) :
  image + météo -> « fusion »       : concaténation (modèle final T5) ;
  image seule   -> « image_seule »  : concaténation, jeton appris à la place de la météo ;
  météo seule   -> « meteo_seule »  : repli sur le modèle météo seule (la fusion sans image s'effondre) ;
  aucune        -> refus (erreur 422 dans l'API).
Chaque mode a sa température (calibration) et son seuil, choisis sur la validation (src/serving/export.py).

Explications (POST /explain), mêmes définitions qu'en T5 (src/t5/explain.py) calculées sur le graphe ONNX :
  - valeurs de Shapley exactes des deux modalités (4 évaluations, modalité retirée = masque à 0) ;
  - météo : occlusion de chaque variable et de fenêtres de 5 jours (remplacées par la moyenne du train = 0) ;
  - image : occlusion de chaque canal et carte d'occlusion spatiale par blocs de 8 x 8 pixels.
"""
import json
from pathlib import Path
from typing import Optional

import numpy as np

from src.preprocessing.normalize import NormStats
from src.serving.features import FeatureBuilder

ROUTES = ("fusion", "image_seule", "meteo_seule")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class ServingModel:
    def __init__(self, onnx_path: Path, version: str = "local", name: str = "projet7-stress-hydrique",
                 threads: int = 1):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.conf = json.loads(self.sess.get_modelmeta().custom_metadata_map["serving_config"])
        self.name, self.version = name, str(version)
        self.stats = NormStats(self.conf["norm_stats"])
        self.features = FeatureBuilder(self.conf["preprocessing"], self.stats)
        self.image_shape = tuple(self.conf["inputs"]["image_shape"])
        self.meteo_shape = tuple(self.conf["inputs"]["meteo_shape"])
        self.routes = self.conf["routes"]

    @property
    def label(self) -> str:
        return f"{self.name}:{self.version}"

    # ------------------------------------------------------------------ inférence
    @staticmethod
    def route(has_image: bool, has_meteo: bool) -> Optional[str]:
        if has_image and has_meteo:
            return "fusion"
        if has_image:
            return "image_seule"
        return "meteo_seule" if has_meteo else None

    def _batch(self, img: Optional[np.ndarray], met: Optional[np.ndarray], n: int = 1) -> dict:
        x_i = np.zeros((n, *self.image_shape), np.float32) if img is None else np.repeat(img[None], n, 0)
        x_m = np.zeros((n, *self.meteo_shape), np.float32) if met is None else np.repeat(met[None], n, 0)
        return {"image": x_i, "meteo": x_m,
                "mask_image": np.full(n, float(img is not None), np.float32),
                "mask_meteo": np.full(n, float(met is not None), np.float32)}

    def _run(self, feed: dict) -> dict:
        names = [o.name for o in self.sess.get_outputs()]
        return dict(zip(names, self.sess.run(None, feed)))

    def predict(self, img: Optional[np.ndarray], met: Optional[np.ndarray]) -> dict:
        r = self.route(img is not None, met is not None)
        if r is None:
            raise ValueError("aucune modalité")
        out = self._run(self._batch(img, met))
        R = self.routes[r]
        logit = float(out["logit"][0])
        p = float(sigmoid(logit / R["temperature"]))
        stress = p >= R["threshold"]
        return {"route": r, "logit": logit, "probability_stress": p, "threshold": R["threshold"],
                "prediction": self.conf["labels"]["1" if stress else "0"],
                "confidence": p if stress else 1 - p,
                "emb_image": out["emb_image"][0] if img is not None else None}

    # ------------------------------------------------------------------ explications
    def explain(self, img: Optional[np.ndarray], met: Optional[np.ndarray], patch: int = 8, window: int = 5) -> dict:
        r = self.route(img is not None, met is not None)
        if r is None:
            raise ValueError("aucune modalité")
        base = self.predict(img, met)
        res = {"route": r, "logit": base["logit"], "probability_stress": base["probability_stress"]}
        out_key = "logit" if r != "fusion" else "logit_fusion"

        # 1) contribution des modalités (Shapley exact, fusion seulement)
        if r == "fusion":
            fd = self._batch(img, met, 4)                       # coalitions {I, M}, {I}, {M}, {} : masques seulement
            fd["mask_image"] = np.array([1, 1, 0, 0], np.float32)
            fd["mask_meteo"] = np.array([1, 0, 1, 0], np.float32)
            f_im, f_i, f_m, f_0 = (float(v) for v in self._run(fd)["logit_fusion"])
            phi_i = 0.5 * ((f_i - f_0) + (f_im - f_m))
            phi_m = 0.5 * ((f_m - f_0) + (f_im - f_i))
            tot = abs(phi_i) + abs(phi_m)
            res["modalities"] = {"phi_image": phi_i, "phi_meteo": phi_m, "interaction": f_im - f_i - f_m + f_0,
                                 "logit_sans_modalite": f_0,
                                 "part_image": abs(phi_i) / tot if tot else 0.5,
                                 "part_meteo": abs(phi_m) / tot if tot else 0.5}
        else:
            used = "image" if r == "image_seule" else "meteo"
            res["modalities"] = {"part_image": float(used == "image"), "part_meteo": float(used == "meteo"),
                                 "note": f"une seule modalité disponible ({r}) : toute la décision vient d'elle"}

        ref = float(self._run(self._batch(img, met))[out_key][0])
        # 2) météo : variables et fenêtres temporelles
        if met is not None:
            feats = self.conf["inputs"]["meteo_features"]
            T = met.shape[0]
            wins = [(s, min(s + window, T)) for s in range(0, T, window)]
            fd = self._batch(img, met, len(feats) + len(wins))
            for k in range(len(feats)):
                fd["meteo"][k, :, k] = 0.0
            for j, (s, e) in enumerate(wins):
                fd["meteo"][len(feats) + j, s:e, :] = 0.0
            d = ref - self._run(fd)[out_key]
            res["meteo"] = {"variables": {f: float(d[k]) for k, f in enumerate(feats)},
                            "fenetres": [{"jours": f"J-{T - s} à J-{T - e + 1}", "effet": float(d[len(feats) + j])}
                                         for j, (s, e) in enumerate(wins)]}
        # 3) image : canaux et carte d'occlusion spatiale
        if img is not None:
            chans = self.conf["inputs"]["image_channels"]
            H, W = img.shape[1:]
            cells = [(y, x) for y in range(0, H, patch) for x in range(0, W, patch)]
            fd = self._batch(img, met, len(chans) + len(cells))
            for k in range(len(chans)):
                fd["image"][k, k] = 0.0
            for j, (y, x) in enumerate(cells):
                fd["image"][len(chans) + j, :-1, y:y + patch, x:x + patch] = 0.0
            d = ref - self._run(fd)[out_key]
            res["image"] = {"canaux": {c: float(d[k]) for k, c in enumerate(chans)},
                            "carte_occlusion": d[len(chans):].reshape(H // patch, W // patch).round(4).tolist(),
                            "taille_bloc": patch}
        res["unite"] = "logit (effet = logit complet - logit avec l'élément remplacé par la moyenne du train)"
        return res
