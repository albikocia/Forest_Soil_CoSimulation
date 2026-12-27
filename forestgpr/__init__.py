"""forest_gpr: above-ground simulation + soil + SPHY water balance -> gprMax GPR models."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def p(rel: str) -> Path:
    """Path relative to the project root."""
    return ROOT / rel
