"""Fusionne récursivement un fichier de surcharges YAML dans un fichier de paramètres (en place).

Usage : python tools/apply_overrides.py configs/params.yaml configs/ci_overrides.yaml
"""
import sys

import yaml


def merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        base[k] = merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


if __name__ == "__main__":
    target, overrides = sys.argv[1], sys.argv[2]
    with open(target, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(overrides, encoding="utf-8") as f:
        cfg = merge(cfg, yaml.safe_load(f))
    with open(target, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    print(f"{overrides} appliqué à {target}")
