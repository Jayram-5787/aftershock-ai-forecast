"""Every setting someone may change, with its default. Env vars override (prefix AFTERSHOCK_)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

# A checkout has resources next to pyproject.toml. A built wheel includes them
# inside the package and keeps writable user settings and caches outside it.
_PACKAGE = Path(__file__).resolve().parent
_BUNDLED = _PACKAGE / "resources"
ROOT = Path.cwd() if _BUNDLED.is_dir() else _PACKAGE.parents[1]
ASSETS = _BUNDLED if _BUNDLED.is_dir() else ROOT


@dataclass(frozen=True)
class Settings:
    cell_km: float = 5.0  # grid cell size
    radius_km: float = 150.0  # forecast area around the epicentre
    t0_hours: float = 24.0  # forecast issued this long after the mainshock
    window_days: float = 365.0  # label window after T0
    label_mag: float = 4.0  # an aftershock of at least this magnitude makes a cell positive
    catalog_min_mag: float = 4.0  # catalogue cut used for every query (global completeness)
    background_years: float = 5.0  # pre-mainshock seismicity window
    near_km: float = 10.0  # radius for the per-cell event counts
    mainshock_min_mag: float = 7.0
    mainshock_max_depth_km: float = 70.0
    start_year: int = 2010
    end_year: int = 2024
    seed: int = 42
    # Held out for the demo and the test metrics: never used in training.
    heldout_ids: tuple[str, ...] = (
        "us20002926",  # Nepal 2015 M7.8
        "us6000jllz",  # Türkiye 2023 M7.8
        "us6000m0xl",  # Noto, Japan 2024 M7.5
    )
    data_dir: Path = field(default_factory=lambda: ROOT / "data" / "processed")
    model_path: Path = field(default_factory=lambda: ASSETS / "models" / "m1.json")
    static_dir: Path = field(default_factory=lambda: ASSETS / "app" / "static")
    allow_live: bool = True  # on-demand forecasts for any ComCat event id (needs internet)


def load_settings(env_file: Path | None = None) -> Settings:
    """Read defaults, the project .env and finally process variables, in that order."""
    defaults = Settings()
    local = dotenv_values(env_file or ROOT / ".env", encoding="utf-8-sig")
    env = {**local, **os.environ}

    def positive(key: str, default: float) -> float:
        try:
            value = float(env.get(key, default))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a number") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
        return value

    live = env.get("AFTERSHOCK_ALLOW_LIVE", "1")
    if live not in {"0", "1"}:
        raise ValueError("AFTERSHOCK_ALLOW_LIVE must be 0 or 1")
    cell = positive("AFTERSHOCK_CELL_KM", defaults.cell_km)
    radius = positive("AFTERSHOCK_RADIUS_KM", defaults.radius_km)
    mag = positive("AFTERSHOCK_LABEL_MAG", defaults.label_mag)
    if cell / math.sqrt(2) > radius:
        raise ValueError("The radius is too small to contain a grid cell centre")
    if mag < defaults.catalog_min_mag:
        raise ValueError("AFTERSHOCK_LABEL_MAG cannot be below the M4 catalogue cutoff")
    return Settings(cell_km=cell, radius_km=radius, label_mag=mag, allow_live=live == "1")
