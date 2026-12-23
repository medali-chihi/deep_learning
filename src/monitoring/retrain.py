"""T6 — Partie D.3 : boucle de réentraînement (challenger contre champion, promotion dans le registre).

Déclenchée par une alerte de dérive image (scénario : images plus sombres). Étapes :
  1. nouvelles données : acquisitions simulées sous la nouvelle condition (réflectances x facteur tiré dans
     `darkening_range`, NDVI inchangé comme pour des DN assombris), ajoutées au jeu d'entraînement versionné par DVC ;
  2. entraînement du challenger : ré-ajustement du champion (mêmes hyperparamètres, `epochs` fixes, aucune
     sélection sur les jeux de comparaison) ;
  3. comparaison sur deux jeux de référence de la saison de validation : d'origine, et assombri
     (`reference_darkening`) = conditions de production actuelles ;
  4. promotion si gain >= `min_gain_drift` sur la référence dérivée ET perte <= `max_loss_clean` sur l'origine
     (critères déclarés dans params.yaml avant l'expérience). Le challenger est toujours enregistré (alias
     « challenger ») ; s'il est promu, il devient « champion » et l'ancien garde l'alias « precedent ».
     L'API vérifie l'alias toutes les `reload_interval_s` secondes et charge la nouvelle version sans redémarrer.

Sorties : models/t6/challenger.pt, models/t6/challenger/ (paquet), reports/t6/retrain/{decision.json, decision.md}
Usage   : python -m src.monitoring.retrain [--register]
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.common import get_logger, load_config
from src.data.dataset import MultimodalDataset
from src.models.multimodal import compute_loss
from src.t5.common import auprc, final_path, load_model, run_model, write_json
from src.train import make_loader, set_seed

log = get_logger("monitoring.retrain")


class DarkenedDataset(MultimodalDataset):
    """Même lecture et même normalisation que l'entraînement ; réflectances multipliées par un facteur (fixe ou tiré
    à chaque accès) AVANT la normalisation, ce qui équivaut à assombrir les DN du patch brut."""

    def __init__(self, cfg: dict, split, factor: float = 1.0, factor_range=None, train: bool = False, seed: int = 0):
        super().__init__(cfg, split, train=train, seed=seed)
        extra = set(cfg["alignment"]["image_extra_channels"])
        self.refl = [i for i, c in enumerate(self.norm.image_channels) if c not in extra]
        self.factor, self.range = factor, factor_range
        self.rng = np.random.default_rng(seed)
        self.raw = []
        for r in self.items.itertuples():
            with np.load(self.dir / r.sample_file) as z:
                self.raw.append({"image": z["image"], "valid": z["valid"], "meteo": z["meteo"],
                                 "y": np.float32(r.label), "id": r.sample_id})

    def __getitem__(self, i: int) -> dict:
        r = self.raw[i]
        f = self.factor if self.range is None else float(self.rng.uniform(*self.range))
        img = r["image"].copy()
        img[self.refl] *= f
        x = {"image": self.norm.image(img, r["valid"]), "meteo": self.norm.meteo(r["meteo"])}
        inputs = {m: torch.from_numpy(self.tf[m](v) if m in self.tf else v.copy()) for m, v in x.items()}
        return {"inputs": inputs, "mask": {m: True for m in inputs}, "y": torch.tensor(r["y"]), "id": r["id"]}


def finetune(cfg: dict, model, ck: dict, R: dict):
    set_seed(R["seed"])
    T = ck.get("train_cfg") or cfg["train"]
    ds = DarkenedDataset(cfg, "train", factor_range=tuple(R["darkening_range"]), train=True, seed=R["seed"])
    loader = make_loader(ds, T["batch_size"], True, R["seed"])
    y = np.array([r["y"] for r in ds.raw])
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    model = copy.deepcopy(model).train()
    opt = torch.optim.AdamW(model.parameters(), lr=R["lr"], weight_decay=T["weight_decay"])
    aux = ck["model_cfg"].get("aux_loss_weight", 0.0)
    hist = []
    for ep in range(R["epochs"]):
        tot = 0.0
        for b in loader:
            opt.zero_grad()
            out = model(b["inputs"], b["mask"], b.get("lengths"))
            loss = compute_loss(out, b["y"], pos_weight, aux)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T.get("grad_clip", 1.0))
            opt.step()
            tot += float(loss) * len(b["y"])
        hist.append(tot / len(ds))
        log.info("Époque %d/%d : perte %.4f", ep + 1, R["epochs"], hist[-1])
    return model.eval(), hist


def score(cfg: dict, model, split: str, factor: float) -> float:
    ds = DarkenedDataset(cfg, split, factor=factor)
    bs = list(make_loader(ds, 256, False, 0))
    y = np.concatenate([b["y"].numpy() for b in bs])
    return auprc(y, run_model(model, bs)["p"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--register", action="store_true", help="enregistre le challenger et le promeut si les critères "
                                                              "sont remplis")
    ap.add_argument("--trigger", default=None, help="résultat du monitoring (scenario.json) : réentraîne seulement si "
                                                    "une alerte de dérive image a été levée")
    a = ap.parse_args()
    cfg = load_config(a.config)
    T6, R = cfg["t6"], cfg["t6"]["retrain"]
    out = Path(T6["out_dir"]) / "retrain"
    out.mkdir(parents=True, exist_ok=True)
    if a.trigger:
        alert = json.loads(Path(a.trigger).read_text(encoding="utf-8"))["premiere_alerte"].get("image")
        if not alert:
            log.info("Aucune alerte de dérive image : pas de réentraînement")
            write_json(out / "decision.json", {"declenchement": None, "promotion": False})
            (out / "decision.md").write_text(
                "# T6 — Réentraînement\n\nAucune alerte de dérive image : non déclenché.\n", encoding="utf-8")
            return
        log.info("Réentraînement déclenché par l'alerte de dérive image de la période %s", alert)
    ch = T6["champion"]
    champion, ck = load_model(final_path(cfg, ch["variant"], ch["seed"]))
    challenger, hist = finetune(cfg, champion, ck, R)
    Path("models/t6").mkdir(parents=True, exist_ok=True)
    ck_c = {**ck, "state_dict": challenger.state_dict(), "retrain": R, "mlflow_run_id": None}
    torch.save(ck_c, "models/t6/challenger.pt")

    f = R["reference_darkening"]
    res = {}
    for name, model in (("champion", champion), ("challenger", challenger)):
        res[name] = {"val_origine": score(cfg, model, "val", 1.0), "val_assombrie": score(cfg, model, "val", f),
                     "test_origine": score(cfg, model, "test", 1.0), "test_assombri": score(cfg, model, "test", f)}
    gain = res["challenger"]["val_assombrie"] - res["champion"]["val_assombrie"]
    loss = res["champion"]["val_origine"] - res["challenger"]["val_origine"]
    promote = bool(gain >= R["min_gain_drift"] and loss <= R["max_loss_clean"])
    decision = {"declenchement": alert if a.trigger else "manuel",
                "criteres": {"gain_min_reference_derivee": R["min_gain_drift"],
                             "perte_max_reference_origine": R["max_loss_clean"], "facteur_reference": f},
                "resultats": res, "gain_reference_derivee": gain, "perte_reference_origine": loss,
                "promotion": promote, "pertes_entrainement": hist}
    log.info("Champion %s | challenger %s | gain dérivé %+.3f, perte origine %+.3f -> %s",
             {k: round(v, 3) for k, v in res["champion"].items()},
             {k: round(v, 3) for k, v in res["challenger"].items()},
             gain, loss, "PROMOTION" if promote else "pas de promotion")

    if a.register:
        from src.serving.export import build_package
        from src.serving.registry import promote as do_promote
        from src.serving.registry import register, tracking_uri
        pkg = Path("models/t6/challenger")
        build_package(cfg, challenger, ck_c, pkg, out / "package",
                      {"variant": ch["variant"], "seed": ch["seed"],
                       "origine": f"réentraînement T6 (images assombries {R['darkening_range']})",
                       "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        uri = tracking_uri(cfg)
        reg = register(pkg, T6["registry_name"], "challenger", T6["experiment"], uri,
                       extra_tags={"gain_reference_derivee": f"{gain:.4f}", "promu": str(promote)})
        decision["registre"] = reg
        if promote:
            decision["promotion_registre"] = do_promote(T6["registry_name"], reg["version"], uri, T6["alias"])
    write_json(out / "decision.json", decision)
    _write_md(decision, out / "decision.md")


def _write_md(d: dict, out: Path) -> None:
    import pandas as pd
    t = pd.DataFrame(d["resultats"]).T.round(3)
    c = d["criteres"]
    lines = ["# T6 — Réentraînement (challenger contre champion)", "",
             f"Critères (déclarés avant l'expérience) : gain ≥ {c['gain_min_reference_derivee']} d'AUC-PR sur la "
             f"validation assombrie (facteur {c['facteur_reference']}) et perte ≤ {c['perte_max_reference_origine']} "
             "sur la validation d'origine. Le test est rapporté pour information.", "",
             t.to_markdown(), "",
             f"Gain sur la référence dérivée : {d['gain_reference_derivee']:+.3f} ; perte sur la référence d'origine : "
             f"{d['perte_reference_origine']:+.3f} -> **{'promotion' if d['promotion'] else 'pas de promotion'}**.", ""]
    if "registre" in d:
        lines.append(f"Registre : {json.dumps(d['registre'], ensure_ascii=False)}")
    out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
