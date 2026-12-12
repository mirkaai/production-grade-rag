from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"


def _load(name: str) -> dict:
    with open(CONFIG_DIR / name, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache
def settings() -> dict:
    return _load("settings.yaml")


@lru_cache
def prompts() -> dict:
    return _load("prompts.yaml")


@lru_cache
def thresholds() -> dict:
    return _load("eval_thresholds.yaml")


def path(relative: str) -> Path:
    """Resolve a path from settings.yaml relative to the project root."""
    return ROOT / relative
