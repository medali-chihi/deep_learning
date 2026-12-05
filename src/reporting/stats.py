"""Rapport de statistiques automatique sur toute la chaîne (volumes, rejets, labels par split).

Entrées  : data/raw/sites.csv, data/raw/sentinel2/index.csv, data/interim/meteo.csv,
           data/interim/sentinel2/index.csv, data/processed/{index.csv,label_params.json,splits/}
Sorties  : data/processed/reports/stats.json  et  stats.md

Usage :
    python -m src.reporting.stats --config configs/params.yaml
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.common import get_logger, load_config

log = get_logger("reporting.stats")


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    P = cfg["paths"]
    sites = pd.read_csv(P["sites_csv"])
    raw = pd.read_csv(Path(P["raw_sentinel2"]) / "index.csv")
    raw = raw[raw["site_id"].isin(sites["site_id"])]
    met = pd.read_csv(P["interim_meteo"])
    interim = pd.read_csv(Path(P["interim_sentinel2"]) / "index.csv")
    proc = pd.read_csv(P["processed_index"])
    label_params = json.loads((Path(P["processed_index"]).parent / "label_params.json").read_text(encoding="utf-8"))
    splits = {s: pd.read_csv(Path(P["splits_dir"]) / f"{s}.csv") for s in ("train", "val", "test")}

    status = raw["status"].value_counts().to_dict()
    n_tried = len(raw)
    per_site = (raw.pivot_table(index="site_id", columns="status", values="item_id", aggfunc="count", fill_value=0)
                .reset_index())
    per_site["taux_rejet_%"] = (100 * (1 - per_site.get("kept", 0) / per_site.drop(columns="site_id").sum(1))).round(1)
    per_split = pd.DataFrame([{
        "split": s, "n": len(g), "n_stress": int(g["label"].sum()),
        "%_stress": round(100 * g["label"].mean(), 1) if len(g) else None,
        "saisons": ", ".join(sorted(g["season"].unique())), "sites": g["site_id"].nunique(),
    } for s, g in splits.items()])
    per_season = (proc.groupby("season").agg(n=("label", "size"), pct_stress=("label", "mean"),
                                             ndmi_moyen=("ndmi_mean", "mean"), pluie_moy_mm=("rain_window_mm", "mean"))
                  .round(3).reset_index())

    stats = {
        "sites": int(len(sites)),
        "sentinel2_raw": {"tentes": n_tried, "statuts": status,
                          "taux_rejet_total_%": round(100 * (1 - status.get("kept", 0) / max(n_tried, 1)), 1),
                          "taux_rejet_nuages_%": round(100 * status.get("rejected_cloud", 0) / max(n_tried, 1), 1)},
        "meteo_interim": {"lignes": int(len(met)), "sites": int(met["site_id"].nunique()),
                          "valeurs_manquantes": int(met.drop(columns=["date", "site_id"]).isna().sum().sum())},
        "sentinel2_interim": {"patchs": int(len(interim)), "valid_frac_moy": round(float(interim["valid_frac"].mean()), 3)},
        "processed": {"echantillons": int(len(proc)), "rejets_alignement": label_params["alignment_rejects"],
                      "seuil_ndmi": round(label_params["ndmi_threshold"], 4),
                      "seuil_pluie_mm": label_params["rain_threshold_mm"],
                      "%_stress_global": round(100 * proc["label"].mean(), 1)},
        "splits": per_split.to_dict("records"),
    }
    out = Path(P["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    md = f"""# Rapport de statistiques — données du projet 7 (généré automatiquement)

## Chaîne de traitement
| Étape | Volume |
|---|---|
| Sites (WorldCover cropland) | {len(sites)} |
| Patchs Sentinel-2 tentés | {n_tried} |
| Gardés / rejet nuages / rejet no-data / erreurs | {status.get('kept', 0)} / {status.get('rejected_cloud', 0)} / {status.get('rejected_nodata', 0)} / {status.get('error', 0)} |
| Taux de rejet total | {stats['sentinel2_raw']['taux_rejet_total_%']} % |
| Lignes météo (interim) / valeurs manquantes | {len(met)} / {stats['meteo_interim']['valeurs_manquantes']} |
| Échantillons alignés (processed) | {len(proc)} |
| Rejets à l'alignement | {label_params['alignment_rejects']} |

## Label
Stress = 1 si NDMI moyen < **{label_params['ndmi_threshold']:.4f}** ({label_params['ndmi_threshold_mode']}, p{label_params['ndmi_percentile']} calculé sur {', '.join(label_params['ndmi_computed_on_seasons'])})
ET pluie cumulée ({label_params['rain_var']}) sur {label_params['window_days']} j < **{label_params['rain_threshold_mm']} mm**.
Taux de stress global : **{stats['processed']['%_stress_global']} %**.

## Par split
{md_table(per_split)}

## Par saison
{md_table(per_season)}

## Par site (Sentinel-2 brut)
{md_table(per_site)}
"""
    (out / "stats.md").write_text(md, encoding="utf-8")
    log.info("Rapport écrit : %s et %s", out / "stats.md", out / "stats.json")
    log.info("Résumé : %s", json.dumps(stats["processed"], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    main(parser.parse_args().config)
