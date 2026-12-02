"""Merge GSI DEM tiles into a single elevation grid in EPSG:6678.

* Target grid: 1 m spacing, cell-centre registered, covering georef plane bounds
  (row 0 = north edge, col 0 = west edge). Grid node (i, j) is at
  x = xmin + j * 1.0, y = ymax - i * 1.0.
* Each node is projected to lon/lat (JGD2011) then to Web-Mercator pixel space of
  each DEM layer and sampled bilinearly (NaN-aware).
* Priority: DEM1A -> DEM5A -> DEM5B -> DEM5C -> DEM10B. The source of every node
  is recorded in a uint8 source map (1=1A, 2=5A, 3=5B, 4=5C, 5=10B, 9=estimated).
* No-data is never treated as 0 m.

Outputs (data/processed/):
    dem_merged.npy   float32 elevation (m, T.P.), NaN where no layer had data
    dem_source.npy   uint8 source code per node
    dem_grid.json    grid definition
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from common import PROCESSED, RAW, load_georef, lonlat_to_world_px, plane_to_lonlat, save_json

LAYERS = [  # (code, layer dir, zoom, label)
    (1, "dem1a_png", 17, "DEM1A"),
    (2, "dem5a_png", 15, "DEM5A"),
    (3, "dem5b_png", 15, "DEM5B"),
    (4, "dem5c_png", 15, "DEM5C"),
    (5, "dem_png", 14, "DEM10B"),
]
RES = 1.0


def decode_png(path: Path) -> np.ndarray:
    a = np.array(Image.open(path).convert("RGB")).astype(np.int64)
    x = a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2]
    h = np.where(x < 2 ** 23, x, x - 2 ** 24).astype(np.float64) * 0.01
    h[x == 2 ** 23] = np.nan
    return h


def mosaic(layer: str, z: int):
    root = RAW / "dem" / layer / str(z)
    tiles = {}
    for p in root.glob("*/*.png"):
        tiles[(int(p.parent.name), int(p.stem))] = p
    if not tiles:
        return None
    xs = [k[0] for k in tiles]
    ys = [k[1] for k in tiles]
    tx0, ty0 = min(xs), min(ys)
    nx, ny = max(xs) - tx0 + 1, max(ys) - ty0 + 1
    m = np.full((ny * 256, nx * 256), np.nan)
    for (tx, ty), p in tiles.items():
        m[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = decode_png(p)
    return m, tx0 * 256, ty0 * 256


def sample_bilinear(m, px, py):
    """Bilinear sample at pixel-space coords (pixel centres at i+0.5). NaN-aware:
    if some of the 4 neighbours are NaN, the valid ones are re-weighted; if all
    are NaN the result is NaN."""
    fx = px - 0.5
    fy = py - 0.5
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    tx = fx - x0
    ty = fy - y0
    H, W = m.shape
    acc = np.zeros(px.shape)
    wsum = np.zeros(px.shape)
    for dx, dy, w in ((0, 0, (1 - tx) * (1 - ty)), (1, 0, tx * (1 - ty)),
                      (0, 1, (1 - tx) * ty), (1, 1, tx * ty)):
        xi = np.clip(x0 + dx, 0, W - 1)
        yi = np.clip(y0 + dy, 0, H - 1)
        v = m[yi, xi]
        ok = ~np.isnan(v)
        acc += np.where(ok, v * w, 0)
        wsum += np.where(ok, w, 0)
    out = np.full(px.shape, np.nan)
    good = wsum > 0.25  # at least ~a quarter of the support is valid
    out[good] = acc[good] / wsum[good]
    return out


def main():
    g = load_georef()
    xmin, ymin, xmax, ymax = g["plane"]["bounds"]
    nx = int(round((xmax - xmin) / RES)) + 1
    ny = int(round((ymax - ymin) / RES)) + 1
    xs = xmin + np.arange(nx) * RES
    ys = ymax - np.arange(ny) * RES
    X, Y = np.meshgrid(xs, ys)
    lon, lat = plane_to_lonlat(X.ravel(), Y.ravel())
    lon = np.asarray(lon)
    lat = np.asarray(lat)

    dem = np.full(X.size, np.nan)
    src = np.zeros(X.size, np.uint8)
    stats = {}
    for code, layer, z, label in LAYERS:
        mo = mosaic(layer, z)
        if mo is None:
            stats[label] = {"available": False}
            continue
        m, ox, oy = mo
        px, py = lonlat_to_world_px(lon, lat, z)
        v = sample_bilinear(m, px - ox, py - oy)
        fill = np.isnan(dem) & ~np.isnan(v)
        dem[fill] = v[fill]
        src[fill] = code
        stats[label] = {"available": True, "zoom": z, "nodes_used": int(fill.sum()),
                        "fraction": float(fill.sum() / X.size),
                        "layer_valid_fraction": float((~np.isnan(v)).sum() / X.size)}
        print(f"{label:7s}: fills {fill.sum():8d} nodes ({fill.mean() * 100:5.2f} %), "
              f"layer valid {(~np.isnan(v)).mean() * 100:5.2f} %")
    dem = dem.reshape(ny, nx).astype(np.float32)
    src = src.reshape(ny, nx)
    print(f"remaining NaN: {np.isnan(dem).sum()}  range {np.nanmin(dem):.2f}..{np.nanmax(dem):.2f} m")
    np.save(PROCESSED / "dem_merged.npy", dem)
    np.save(PROCESSED / "dem_source.npy", src)
    save_json(PROCESSED / "dem_grid.json", {
        "crs": "EPSG:6678", "res": RES, "nx": nx, "ny": ny, "xmin": xmin, "ymax": ymax,
        "xmax": xmin + (nx - 1) * RES, "ymin": ymax - (ny - 1) * RES,
        "registration": "node (i,j): x = xmin + j*res, y = ymax - i*res",
        "source_codes": {str(c): l for c, _, _, l in LAYERS}, "layers": stats})


if __name__ == "__main__":
    main()
