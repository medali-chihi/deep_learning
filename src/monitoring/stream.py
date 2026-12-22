"""Construction de requêtes « production » à partir des données brutes du projet (tests, scénario de dérive,
test de charge, exemples de l'interface).

Une requête = patch Sentinel-2 au format de l'ingestion (.npz : bands, scl, band_names, date) + série météo
journalière (.csv : date + 9 variables, 40 jours avant l'image). Minimisation : les coordonnées, l'emprise, la
tuile et l'identifiant de la parcelle présents dans les fichiers bruts ne sont PAS transmis.
Dérive simulée : assombrissement de l'image (DN x facteur, ex. dégradation capteur / brume), image absente.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd

RAW_S2 = Path("data/raw/sentinel2")
RAW_METEO = Path("data/raw/meteo")


class RequestFactory:
    def __init__(self, cfg: dict, margin_days: int = 10):
        self.cfg = cfg
        self.params = cfg["meteo"]["parameters"]
        self.days = cfg["alignment"]["window_days"] + margin_days
        self.index = pd.read_csv(cfg["paths"]["processed_index"])
        self._met = {}

    def meteo_frame(self, site: str) -> pd.DataFrame:
        if site not in self._met:
            df = pd.read_csv(next(RAW_METEO.glob(f"meteo_{site}_*.csv")), parse_dates=["date"])
            self._met[site] = df[["date"] + self.params]
        return self._met[site]

    def build(self, sample_id: str, darkening: float = 1.0, image: bool = True, meteo: bool = True) -> dict:
        r = self.index[self.index.sample_id == sample_id].iloc[0]
        date = pd.Timestamp(r.date)
        out = {"sample_id": sample_id, "label": int(r.label), "date": f"{date:%Y-%m-%d}", "files": {}}
        if image:
            with np.load(RAW_S2 / r.interim_file) as z:
                bands = z["bands"]
                if darkening != 1.0:
                    bands = np.clip(np.rint(bands.astype(np.float32) * darkening), 0, 65535).astype(np.uint16)
                buf = io.BytesIO()
                np.savez_compressed(buf, bands=bands, scl=z["scl"], band_names=z["band_names"],
                                    date=np.array(out["date"]))
            out["files"]["image"] = ("patch.npz", buf.getvalue(), "application/octet-stream")
        if meteo:
            m = self.meteo_frame(r.site_id)
            w = m[(m.date >= date - pd.Timedelta(days=self.days)) & (m.date < date)]
            out["files"]["meteo"] = ("meteo.csv", w.to_csv(index=False, date_format="%Y-%m-%d").encode(), "text/csv")
        return out

    def ids(self, season: str = None, split_csv: str = None) -> list:
        if split_csv:
            return pd.read_csv(split_csv)["sample_id"].tolist()
        d = self.index if season is None else self.index[self.index.season == season]
        return d["sample_id"].tolist()
