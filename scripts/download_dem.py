"""Download GSI elevation tiles (標高タイル) covering the study area.

Sources (国土地理院 標高タイル, https://maps.gsi.go.jp/development/demtile.html):
    dem1a_png  z17  DEM1A (1 m mesh, airborne LiDAR)          -- priority 1
    dem5a_png  z15  DEM5A (5 m mesh, airborne LiDAR)          -- priority 2
    dem5b_png  z15  DEM5B (5 m mesh, photogrammetry)          -- priority 3
    dem5c_png  z15  DEM5C (5 m mesh, photogrammetry, fill)    -- priority 4
    dem_png    z14  DEM10B (10 m mesh, contour-derived)       -- gap filling only

Tiles are cached under data/raw/dem/<layer>/<z>/<x>/<y>.png; a 404 (no
coverage) is recorded as an empty ``.none`` marker so re-runs are offline.
"""
from __future__ import annotations

import math
from pathlib import Path

from common import RAW, http_get, load_georef, plane_to_lonlat, save_json, tile_range

LAYERS = [
    ("dem1a_png", 17, "DEM1A"),
    ("dem5a_png", 15, "DEM5A"),
    ("dem5b_png", 15, "DEM5B"),
    ("dem5c_png", 15, "DEM5C"),
    ("dem_png", 14, "DEM10B"),
]
BASE = "https://cyberjapandata.gsi.go.jp/xyz/{layer}/{z}/{x}/{y}.png"
EXTRA_M = 60.0  # download margin beyond the plane bounds (for resampling at edges)


def lonlat_bounds():
    g = load_georef()
    xmin, ymin, xmax, ymax = g["plane"]["bounds"]
    xs = [xmin - EXTRA_M, xmax + EXTRA_M]
    ys = [ymin - EXTRA_M, ymax + EXTRA_M]
    lons, lats = [], []
    for x in xs:
        for y in ys:
            lo, la = plane_to_lonlat(x, y)
            lons.append(lo)
            lats.append(la)
    return min(lons), min(lats), max(lons), max(lats)


def main():
    lon0, lat0, lon1, lat1 = lonlat_bounds()
    print(f"download bbox lon {lon0:.5f}..{lon1:.5f} lat {lat0:.5f}..{lat1:.5f}")
    summary = {}
    for layer, z, label in LAYERS:
        tx0, ty0, tx1, ty1 = tile_range(lon0, lat0, lon1, lat1, z)
        got = missing = 0
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                p = RAW / "dem" / layer / str(z) / str(tx) / f"{ty}.png"
                none = p.with_suffix(".none")
                if p.exists():
                    got += 1
                    continue
                if none.exists():
                    missing += 1
                    continue
                data = http_get(BASE.format(layer=layer, z=z, x=tx, y=ty))
                p.parent.mkdir(parents=True, exist_ok=True)
                if data is None:
                    none.touch()
                    missing += 1
                else:
                    p.write_bytes(data)
                    got += 1
        n = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
        summary[label] = {"layer": layer, "zoom": z, "tiles": [tx0, ty0, tx1, ty1],
                          "available": got, "missing": missing, "total": n}
        print(f"{label:7s} z{z}: {got}/{n} tiles available ({missing} not covered)")
    save_json(RAW / "dem" / "download_summary.json", summary)


if __name__ == "__main__":
    main()
