"""Landcover colour map (1 m, palette PNG) and the overview minimap.

Vegetation is never modelled: forests / parks are shown only by ground colour
(spec section 8). Classes are rasterised from OSM polygons, largest first, so
smaller nested features (a wood inside a park) win.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from common import ASSETS, PROCESSED, save_json
from geo_grid import Grid, area_polygons, osm_elements, way_xy

# class id -> (hex colour, label)
CLASSES = {
    0: ("#e3dfd7", "市街地・その他"),
    1: ("#a9c79a", "森林"),
    2: ("#cfe2b6", "公園・草地"),
    3: ("#d7dccb", "墓地"),
    4: ("#e6dcc0", "河原・砂礫"),
    5: ("#a9bcc6", "水域（河床は推定）"),
}


def classify(t):
    if t.get("natural") in ("wood",) or t.get("landuse") == "forest":
        return 1
    if t.get("leisure") in ("park", "garden", "pitch", "golf_course") or t.get("landuse") in (
            "grass", "recreation_ground", "meadow", "village_green", "greenfield") or t.get("natural") in (
            "grassland", "scrub", "heath"):
        return 2
    if t.get("amenity") == "grave_yard" or t.get("landuse") == "cemetery":
        return 3
    if t.get("natural") in ("sand", "shingle", "bare_rock", "scree"):
        return 4
    return None


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def main():
    G = Grid()
    polys = []
    for tags, ext, holes in area_polygons(osm_elements(), lambda t: classify(t) is not None):
        cls = classify(tags)
        x, y = ext[:, 0], ext[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        polys.append((area, cls, ext, holes))
    polys.sort(key=lambda p: -p[0])
    lc = Image.new("P", (G.nx, G.ny), 0)
    dr = ImageDraw.Draw(lc)
    for area, cls, ext, holes in polys:
        c, r = G.to_grid(ext[:, 0], ext[:, 1])
        dr.polygon(list(zip(c.tolist(), r.tolist())), fill=cls)
        for h in holes:
            c, r = G.to_grid(h[:, 0], h[:, 1])
            dr.polygon(list(zip(c.tolist(), r.tolist())), fill=0)
    arr = np.array(lc)
    wmask = np.load(PROCESSED / "water_mask.npy")
    arr[wmask] = 5
    lc = Image.fromarray(arr, "P")
    pal = []
    for k in range(256):
        pal += list(hexrgb(CLASSES[k][0])) if k in CLASSES else [0, 0, 0]
    lc.putpalette(pal)
    lc.save(ASSETS / "landcover.png", optimize=True)
    x0, z0 = G.to_world(G.xmin - 0.5 * G.res, G.ymax + 0.5 * G.res)
    desc = {"file": "landcover.png", "x0": float(x0), "z0": float(z0), "width": G.nx * G.res, "height": G.ny * G.res,
            "classes": {CLASSES[k][0]: CLASSES[k][1] for k in CLASSES}}
    save_json(PROCESSED / "landcover.json", desc)
    frac = {CLASSES[k][1]: round(float((arr == k).mean() * 100), 1) for k in CLASSES}
    print("landcover", (ASSETS / "landcover.png").stat().st_size // 1024, "KB", frac)

    # ------------------------------------------------------------ minimap (hillshade x landcover)
    H = np.load(PROCESSED / "dem_filled.npy").astype(np.float64)
    gy, gx = np.gradient(ndimage.gaussian_filter(H, 1.0))
    az, alt = np.radians(315), np.radians(45)
    slope = np.arctan(np.hypot(gx, gy) * 1.5)
    aspect = np.arctan2(-gx, gy)
    hs = np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)
    rgb = np.array(lc.convert("RGB")).astype(np.float64) / 255
    shade = 0.55 + 0.45 * hs / max(np.sin(alt), 1e-6)
    img = np.clip(rgb * shade[..., None], 0, 1)
    out = Image.fromarray((img * 255).astype(np.uint8))
    W, Hh = 440, int(round(440 * G.ny / G.nx))
    out = out.resize((W, Hh), Image.LANCZOS)
    # roads
    dr = ImageDraw.Draw(out)
    sx, sy = W / G.nx, Hh / G.ny
    for e in osm_elements():
        t = e.get("tags", {})
        if e["type"] != "way" or t.get("highway") not in ("trunk", "primary", "secondary", "tertiary", "motorway",
                                                         "residential", "unclassified", "trunk_link"):
            continue
        if t.get("tunnel") or t.get("layer", "0").startswith("-"):
            continue
        xy = way_xy(e)
        c, r = G.to_grid(xy[:, 0], xy[:, 1])
        wid = 2 if t["highway"] in ("trunk", "primary", "secondary", "tertiary", "motorway") else 1
        dr.line(list(zip((c * sx).tolist(), (r * sy).tolist())), fill=(250, 250, 248), width=wid)
    out.save(ASSETS / "minimap.jpg", quality=86, optimize=True)
    save_json(PROCESSED / "minimap.json", {"file": "minimap.jpg", "x0": float(x0), "z0": float(z0),
                                           "width": G.nx * G.res, "height": G.ny * G.res})
    print("minimap", (ASSETS / "minimap.jpg").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
