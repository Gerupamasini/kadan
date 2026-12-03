"""Canopy height (tree height above ground) for the study area.

Source: Meta & World Resources Institute, "High Resolution Canopy Height Maps"
(Tolan et al. 2024, Remote Sensing of Environment 300, 113888), global 1 m
canopy height model derived from Maxar imagery calibrated with airborne LiDAR
and GEDI. License CC BY 4.0. Tile 133001202 (EPSG:3857, ~1.19 m pixels,
uint8 metres). Only the rows covering the study area are read (HTTP range
requests through GDAL /vsicurl/), cached in data/raw/canopy/.

Output: data/processed/chm.npy  -- canopy height (m) on the 1 m DEM grid
        (EPSG:6678), bilinear from the 3857 raster. This is a model estimate,
        not a measurement (reported MAE ~2.8 m against airborne LiDAR).
"""
from __future__ import annotations

import os

import numpy as np
from scipy import ndimage

from common import PROCESSED, RAW, plane_to_lonlat, save_json, transformer
from geo_grid import Grid

URL = ("https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/"
       "133001202.tif")
CACHE = RAW / "canopy" / "chm_window.npz"


def fetch_window(x0, y0, x1, y1):
    import rasterio
    from rasterio.windows import from_bounds

    os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("CPL_VSIL_CURL_CHUNK_SIZE", "1048576")
    os.environ.setdefault("VSI_CACHE", "TRUE")
    with rasterio.open("/vsicurl/" + URL) as ds:
        win = from_bounds(x0, y0, x1, y1, ds.transform).round_offsets().round_lengths()
        arr = ds.read(1, window=win)
        tr = ds.window_transform(win)
    return arr, (tr.c, tr.f, tr.a, tr.e)


def main():
    G = Grid()
    # study grid corners -> EPSG:3857 bounds (+ margin)
    xs = [G.xmin, G.xmax, G.xmin, G.xmax]
    ys = [G.ymin, G.ymin, G.ymax, G.ymax]
    lon, lat = plane_to_lonlat(xs, ys)
    mx, my = transformer(6668, 3857).transform(lon, lat)
    m = 60.0
    x0, x1 = min(mx) - m, max(mx) + m
    y0, y1 = min(my) - m, max(my) + m
    if CACHE.exists():
        z = np.load(CACHE)
        arr, tr = z["arr"], tuple(z["tr"])
    else:
        print("reading canopy height window (range requests)...")
        arr, tr = fetch_window(x0, y0, x1, y1)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, arr=arr, tr=np.array(tr))
    print(f"window {arr.shape[1]} x {arr.shape[0]} px, max {arr.max()} m")

    # resample to the DEM grid: node -> lon/lat -> 3857 -> pixel
    rr, cc = np.mgrid[0:G.ny, 0:G.nx]
    px, py = G.to_plane(cc.ravel(), rr.ravel())
    lo, la = plane_to_lonlat(px, py)
    X, Y = transformer(6668, 3857).transform(lo, la)
    ox, oy, sx, sy = tr
    col = (np.asarray(X) - ox) / sx - 0.5
    row = (np.asarray(Y) - oy) / sy - 0.5
    chm = ndimage.map_coordinates(arr.astype(np.float32), [row, col], order=1, mode="nearest").reshape(G.ny, G.nx)
    np.save(PROCESSED / "chm.npy", chm.astype(np.float32))
    veg = chm >= 3
    stats = {"source": "Meta/WRI High Resolution Canopy Height Maps (Tolan et al. 2024), CC BY 4.0, tile 133001202",
             "url": URL, "pixel_m": abs(sx), "cover_ge3m_pct": round(float(veg.mean() * 100), 1),
             "height_p50_where_ge3m": round(float(np.median(chm[veg])), 1) if veg.any() else None,
             "height_p95_where_ge3m": round(float(np.percentile(chm[veg], 95)), 1) if veg.any() else None,
             "height_max": round(float(chm.max()), 1)}
    save_json(PROCESSED / "canopy.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
