"""Shared constants and helpers for the preprocessing pipeline.

All scripts are run from the project root, e.g. ``python3 scripts/download_dem.py``.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ASSETS = ROOT / "public" / "assets"
REFERENCE_IMAGE = ROOT / "reference" / "target_map.png"

# JGD2011 / Japan Plane Rectangular CS X (origin 40N, 140.8333E) -- Miyagi pref.
PLANE_EPSG = 6678
GEO_EPSG = 6668  # JGD2011 geographic

USER_AGENT = "sendai-terrain-preprocess/1.0 (static research viewer)"

for d in (RAW, PROCESSED, ASSETS):
    d.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj, indent: int | None = 2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


# ---------------------------------------------------------------- Web Mercator
def lonlat_to_world_px(lon, lat, zoom: float):
    """Web-Mercator global pixel coordinates (256-px tiles) at a (fractional) zoom."""
    n = 256.0 * (2.0 ** zoom)
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    x = (lon + 180.0) / 360.0 * n
    s = np.sin(np.radians(lat))
    y = (0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


def world_px_to_lonlat(x, y, zoom: float):
    n = 256.0 * (2.0 ** zoom)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    lon = x / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


def tile_range(lon_min, lat_min, lon_max, lat_max, z: int):
    x0, y0 = lonlat_to_world_px(lon_min, lat_max, z)
    x1, y1 = lonlat_to_world_px(lon_max, lat_min, z)
    return (int(x0 // 256), int(y0 // 256), int(x1 // 256), int(y1 // 256))


# ---------------------------------------------------------------- projections
_transformers = {}


def transformer(src: int, dst: int):
    from pyproj import Transformer

    key = (src, dst)
    if key not in _transformers:
        _transformers[key] = Transformer.from_crs(src, dst, always_xy=True)
    return _transformers[key]


def lonlat_to_plane(lon, lat):
    """lon/lat (JGD2011) -> EPSG:6678 easting (x), northing (y) in metres."""
    return transformer(GEO_EPSG, PLANE_EPSG).transform(lon, lat)


def plane_to_lonlat(x, y):
    return transformer(PLANE_EPSG, GEO_EPSG).transform(x, y)


# ---------------------------------------------------------------- HTTP
def http_get(url: str, *, retries: int = 4, timeout: int = 60, data=None) -> bytes | None:
    """GET (or POST when ``data`` is given). Returns None on 404."""
    import requests

    last = None
    for i in range(retries):
        try:
            if data is None:
                r = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
            else:
                r = requests.post(url, data=data, timeout=timeout, headers={"User-Agent": USER_AGENT})
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r.content
            last = f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last = repr(e)
        time.sleep(2 ** i)
    raise RuntimeError(f"failed to fetch {url}: {last}")


def metadata_path() -> Path:
    return PROCESSED / "georef.json"


def load_georef():
    p = metadata_path()
    if not p.exists():
        raise SystemExit("georef.json missing - run scripts/georeference.py first")
    return load_json(p)
