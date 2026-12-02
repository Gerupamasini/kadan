"""GSI orthophoto (全国最新写真（シームレス）) -> ground colour texture.

Tiles: https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg (z18,
~0.47 m/px here), cached in data/raw/photo/. The mosaic is resampled
(bilinear) onto an EPSG:6678 grid aligned with the DEM grid, at PHOTO_RES,
and written as public/assets/photo.jpg (row 0 = north edge).

Attribution: 国土地理院 全国最新写真（シームレス）(地理院タイル).
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy import ndimage

from common import ASSETS, PROCESSED, RAW, http_get, lonlat_to_world_px, plane_to_lonlat, save_json, tile_range
from geo_grid import Grid

Z = 18
PHOTO_RES = 0.8  # m per texel
URL = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg"


def main():
    G = Grid()
    # texture covers the DEM grid cells: [xmin-0.5, xmax+0.5] x [ymin-0.5, ymax+0.5]
    x0, x1 = G.xmin - 0.5 * G.res, G.xmax + 0.5 * G.res
    y0, y1 = G.ymin - 0.5 * G.res, G.ymax + 0.5 * G.res
    W = int(round((x1 - x0) / PHOTO_RES))
    H = int(round((y1 - y0) / PHOTO_RES))
    lons, lats = plane_to_lonlat([x0, x1, x0, x1], [y0, y0, y1, y1])
    tx0, ty0, tx1, ty1 = tile_range(min(lons) - 1e-4, min(lats) - 1e-4, max(lons) + 1e-4, max(lats) + 1e-4, Z)
    cache = RAW / "photo"
    cache.mkdir(parents=True, exist_ok=True)
    mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
    n = 0
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            p = cache / f"{Z}_{tx}_{ty}.jpg"
            if not p.exists():
                d = http_get(URL.format(z=Z, x=tx, y=ty))
                if d is None:
                    continue
                p.write_bytes(d)
            im = Image.open(io.BytesIO(p.read_bytes())).convert("RGB")
            mosaic[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = np.asarray(im)
            n += 1
    print(f"{n} tiles z{Z}, mosaic {mosaic.shape[1]}x{mosaic.shape[0]}")

    # output texel centres -> lon/lat -> mosaic pixel coords
    cx = x0 + (np.arange(W) + 0.5) * PHOTO_RES
    cy = y1 - (np.arange(H) + 0.5) * PHOTO_RES
    X, Y = np.meshgrid(cx, cy)
    lon, lat = plane_to_lonlat(X.ravel(), Y.ravel())
    px, py = lonlat_to_world_px(np.asarray(lon), np.asarray(lat), Z)
    px = px - tx0 * 256 - 0.5
    py = py - ty0 * 256 - 0.5
    out = np.zeros((H * W, 3), np.uint8)
    for c in range(3):
        out[:, c] = np.clip(ndimage.map_coordinates(mosaic[..., c].astype(np.float32), [py, px], order=1), 0, 255)
    img = Image.fromarray(out.reshape(H, W, 3))
    # also resample onto the 1 m DEM nodes (used by generate_materials.py)
    rr, cc = np.mgrid[0:G.ny, 0:G.nx]
    pu = (cc + 0.5) * G.res / PHOTO_RES - 0.5
    pv = (rr + 0.5) * G.res / PHOTO_RES - 0.5
    arr = out.reshape(H, W, 3).astype(np.float32)
    grid = np.stack([ndimage.map_coordinates(arr[..., k], [pv, pu], order=1) for k in range(3)], -1)
    np.save(PROCESSED / "photo_on_grid.npy", np.clip(grid, 0, 255).astype(np.uint8))
    img.save(PROCESSED / "photo_full.png")
    img.save(ASSETS / "photo.jpg", quality=80, optimize=True, progressive=True, subsampling=2)
    wx0, wz0 = G.to_world(x0, y1)
    desc = {"file": "photo.jpg", "x0": float(wx0), "z0": float(wz0), "width": float(x1 - x0), "height": float(y1 - y0),
            "res_m": PHOTO_RES, "source": "国土地理院 全国最新写真（シームレス） z18"}
    save_json(PROCESSED / "photo.json", desc)
    print(f"photo {W}x{H} @ {PHOTO_RES} m -> {(ASSETS / 'photo.jpg').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
