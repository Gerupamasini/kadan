"""Helpers to move between EPSG:6678, the 1 m DEM grid and Three.js world space,
plus OSM geometry extraction in plane coordinates."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from common import PROCESSED, RAW, load_georef, load_json, lonlat_to_plane


class Grid:
    def __init__(self):
        g = load_json(PROCESSED / "dem_grid.json")
        self.res = g["res"]
        self.nx = g["nx"]
        self.ny = g["ny"]
        self.xmin = g["xmin"]
        self.ymax = g["ymax"]
        self.xmax = g["xmax"]
        self.ymin = g["ymin"]
        geo = load_georef()
        self.origin = geo["plane"]["origin"]

    # plane (E, N) -> fractional grid (col, row)
    def to_grid(self, x, y):
        return (np.asarray(x) - self.xmin) / self.res, (self.ymax - np.asarray(y)) / self.res

    def to_plane(self, col, row):
        return self.xmin + np.asarray(col) * self.res, self.ymax - np.asarray(row) * self.res

    # plane -> three.js world (X east, Z south)
    def to_world(self, x, y):
        return np.asarray(x) - self.origin[0], -(np.asarray(y) - self.origin[1])

    def sample(self, dem, x, y):
        c, r = self.to_grid(x, y)
        return ndimage.map_coordinates(dem, [np.atleast_1d(r), np.atleast_1d(c)], order=1, mode="nearest")

    def rasterize(self, polys, value=1, shape=None, base=None):
        """polys: list of (exterior Nx2 plane coords, [holes]) -> uint8 mask."""
        img = Image.new("L", (self.nx, self.ny), 0) if base is None else Image.fromarray(base)
        dr = ImageDraw.Draw(img)
        for ext, holes in polys:
            c, r = self.to_grid(ext[:, 0], ext[:, 1])
            if len(c) >= 3:
                dr.polygon(list(zip(c.tolist(), r.tolist())), fill=value)
            for h in holes:
                c, r = self.to_grid(h[:, 0], h[:, 1])
                if len(c) >= 3:
                    dr.polygon(list(zip(c.tolist(), r.tolist())), fill=0)
        return np.array(img)


def osm_elements():
    return load_json(RAW / "osm.json")["elements"]


def way_xy(e):
    ll = np.array([[g["lon"], g["lat"]] for g in e["geometry"]])
    x, y = lonlat_to_plane(ll[:, 0], ll[:, 1])
    return np.stack([np.asarray(x), np.asarray(y)], 1)


def stitch_rings(segments):
    """Join open member ways of a multipolygon into closed rings."""
    segs = [s.copy() for s in segments if len(s) >= 2]
    rings = []
    while segs:
        cur = segs.pop(0)
        changed = True
        while not np.allclose(cur[0], cur[-1]) and changed:
            changed = False
            for i, s in enumerate(segs):
                if np.allclose(cur[-1], s[0]):
                    cur = np.vstack([cur, s[1:]])
                elif np.allclose(cur[-1], s[-1]):
                    cur = np.vstack([cur, s[::-1][1:]])
                elif np.allclose(cur[0], s[-1]):
                    cur = np.vstack([s, cur[1:]])
                elif np.allclose(cur[0], s[0]):
                    cur = np.vstack([s[::-1], cur[1:]])
                else:
                    continue
                segs.pop(i)
                changed = True
                break
        if len(cur) >= 4:
            rings.append(cur)
    return rings


def area_polygons(elements, pred):
    """Return list of (tags, exterior, holes) for closed ways / multipolygons whose tags satisfy pred."""
    out = []
    for e in elements:
        t = e.get("tags", {})
        if not pred(t):
            continue
        if e["type"] == "way" and "geometry" in e:
            g = e["geometry"]
            if len(g) >= 4 and g[0] == g[-1]:
                out.append((t, way_xy(e), []))
        elif e["type"] == "relation" and t.get("type") == "multipolygon":
            outers, inners = [], []
            for m in e.get("members", []):
                if "geometry" not in m:
                    continue
                ll = np.array([[q["lon"], q["lat"]] for q in m["geometry"] if q])
                if len(ll) < 2:
                    continue
                x, y = lonlat_to_plane(ll[:, 0], ll[:, 1])
                xy = np.stack([np.asarray(x), np.asarray(y)], 1)
                (inners if m.get("role") == "inner" else outers).append(xy)
            for ring in stitch_rings(outers):
                out.append((t, ring, stitch_rings(inners)))
    return out
