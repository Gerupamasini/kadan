"""Buildings as merged LOD1 block models.

Priority
 1. PLATEAU 仙台市 2024 LOD1 (bldg:lod1Solid): footprint = bottom face of the
    solid, roof = top of the solid (absolute elevation, T.P.).
 2. OpenStreetMap building polygons that do not overlap any PLATEAU footprint
    (height from `height`, else `building:levels` x 3.2 m, else by type).

Ground contact: the block base is put 0.3 m below the lowest *rendered*
terrain-mesh height under the footprint, so no building floats on slopes. The
roof keeps PLATEAU's absolute elevation when PLATEAU's ground agrees with the
DEM (within 2.5 m); otherwise roof = base ground + PLATEAU height.

Footprints are simplified (0.3 m) to save triangles; bottom faces are omitted.
All buildings are merged into a few region meshes (2 x 2) -> 4 draw calls.
"""
from __future__ import annotations

import math
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
import shapely
from lxml import etree
from scipy import ndimage
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from common import ASSETS, PROCESSED, RAW, lonlat_to_plane, save_json
from geo_grid import Grid, area_polygons, osm_elements
from meshio import Bundle

NS = {"gml": "http://www.opengis.net/gml", "bldg": "http://www.opengis.net/citygml/building/2.0"}
SIMPLIFY_M = 0.3
REGIONS = 2
LEVEL_H = 3.2
DEFAULT_H = {"house": 7.0, "detached": 7.0, "residential": 9.0, "apartments": 12.0, "garage": 3.0, "shed": 3.0,
             "roof": 4.0, "commercial": 12.0, "retail": 8.0, "office": 15.0, "school": 12.0, "university": 15.0,
             "hospital": 18.0, "temple": 8.0, "shrine": 6.0, "train_station": 8.0, "public": 12.0, "civic": 12.0}


def parse_plateau(path: Path):
    out = []
    for _, b in etree.iterparse(str(path), tag=f"{{{NS['bldg']}}}Building", huge_tree=True):
        mh = b.find("bldg:measuredHeight", NS)
        measured = float(mh.text) if mh is not None and mh.text else -9999
        solids = b.findall(".//bldg:lod1Solid", NS)
        for so in solids:
            rings = []
            for pl in so.iterfind(".//gml:posList", NS):
                v = np.array(pl.text.split(), float).reshape(-1, 3)
                rings.append(v)
            if not rings:
                continue
            zs = np.concatenate([r[:, 2] for r in rings])
            zb, zt = zs.min(), zs.max()
            # bottom face: ring whose vertices all lie at the minimum height
            foot = [r for r in rings if np.allclose(r[:, 2], zb, atol=1e-3) and len(r) >= 4]
            if not foot:
                continue
            ring = max(foot, key=len)
            x, y = lonlat_to_plane(ring[:, 1], ring[:, 0])
            poly = Polygon(np.stack([x, y], 1)).buffer(0)
            if poly.is_empty or poly.area < 1.0:
                continue
            out.append({"poly": poly, "z_bottom": float(zb), "z_top": float(zt), "measured": measured,
                        "id": b.get(f"{{{NS['gml']}}}id"), "src": "plateau"})
        b.clear()
    return out


def osm_buildings():
    res = []
    for tags, ext, holes in area_polygons(osm_elements(), lambda t: "building" in t and t.get("building") != "no"):
        try:
            poly = Polygon(ext, holes).buffer(0)
        except Exception:  # noqa: BLE001
            continue
        if poly.is_empty or poly.area < 4:
            continue
        h = None
        try:
            if "height" in tags:
                h = float(str(tags["height"]).replace("m", "").strip())
            elif "building:levels" in tags:
                h = float(tags["building:levels"]) * LEVEL_H + 1.0
        except ValueError:
            h = None
        if h is None:
            h = DEFAULT_H.get(tags.get("building"), 8.0)
        res.append({"poly": poly, "height": h, "src": "osm", "id": tags.get("name", "")})
    return res


def polys_of(geom):
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type == "MultiPolygon":
        return list(geom.geoms)
    return []


def extrude(poly: Polygon, base: float, top: float, G: Grid):
    """Walls (flat-shaded quads) + roof (earcut). Returns pos (N,3) world, normals, tris."""
    pos, nrm, tri = [], [], []
    n0 = 0
    rings = [np.array(poly.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in poly.interiors]
    for k, ring in enumerate(rings):
        # exterior CCW (plane coords, y north), holes CW -> outward normals for walls
        ccw = shapely.LinearRing(ring).is_ccw
        if (k == 0) != ccw:
            ring = ring[::-1]
        nxt = np.roll(ring, -1, axis=0)
        for a, b in zip(ring, nxt):
            d = b - a
            L = math.hypot(*d)
            if L < 1e-3:
                continue
            # outward normal for CCW ring in (E,N): (dy, -dx)
            ne, nn = d[1] / L, -d[0] / L
            wa = G.to_world(a[0], a[1])
            wb = G.to_world(b[0], b[1])
            quad = [(wa[0], base, wa[1]), (wb[0], base, wb[1]), (wb[0], top, wb[1]), (wa[0], top, wa[1])]
            pos += quad
            nrm += [(ne, 0.0, -nn)] * 4  # world: X=E, Z=-N
            tri += [(n0, n0 + 1, n0 + 2), (n0, n0 + 2, n0 + 3)]
            n0 += 4
    # roof
    verts = np.vstack(rings)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    try:
        idx = earcut.triangulate_float64(verts, ends).reshape(-1, 3)
    except Exception:  # noqa: BLE001
        idx = np.zeros((0, 3), int)
    wx, wz = G.to_world(verts[:, 0], verts[:, 1])
    pos += [(x, top, z) for x, z in zip(wx, wz)]
    nrm += [(0.0, 1.0, 0.0)] * len(verts)
    tri += [tuple(t + n0) for t in idx]
    return np.array(pos), np.array(nrm), np.array(tri, dtype=np.int64).reshape(-1, 3)


def main():
    G = Grid()
    # seat buildings below both terrain levels so they never float when the
    # lightweight terrain is selected (walls simply extend below the ground)
    surf = np.minimum(np.load(PROCESSED / "terrain_high_surface.npy"),
                      np.load(PROCESSED / "terrain_low_surface.npy")).astype(np.float64)
    frame = shapely.box(G.xmin, G.ymin, G.xmax, G.ymax)

    plateau = []
    for p in sorted((RAW / "plateau").glob("*_bldg_*.gml")):
        bs = parse_plateau(p)
        plateau += bs
        print(f"{p.name}: {len(bs)} LOD1 solids")
    plateau = [b for b in plateau if frame.contains(b["poly"].centroid)]
    tree = STRtree([b["poly"] for b in plateau])
    osm = []
    for b in osm_buildings():
        if not frame.contains(b["poly"].centroid):
            continue
        hits = tree.query(b["poly"], predicate="intersects")
        cover = sum(b["poly"].intersection(plateau[i]["poly"]).area for i in hits)
        if cover < 0.2 * b["poly"].area:
            osm.append(b)
    print(f"PLATEAU buildings in area: {len(plateau)}; OSM fallback (not in PLATEAU): {len(osm)}")

    def ground_stats(poly):
        pts = np.vstack([np.array(poly.exterior.coords), np.array(poly.representative_point().coords)])
        c, r = G.to_grid(pts[:, 0], pts[:, 1])
        h = ndimage.map_coordinates(surf, [r, c], order=1, mode="nearest")
        return float(h.min()), float(h.max()), float(h.mean())

    items = []
    agree = []
    for b in plateau + osm:
        poly = b["poly"].simplify(SIMPLIFY_M, preserve_topology=True)
        gmin, gmax, gmean = ground_stats(poly)
        if b["src"] == "plateau":
            h = b["z_top"] - b["z_bottom"]
            d = b["z_bottom"] - gmean
            agree.append(d)
            top = b["z_top"] if abs(d) < 2.5 else gmin + h
        else:
            h = b["height"]
            top = gmin + h
        top = max(top, gmax + 2.0)
        base = gmin - 0.3
        for pg in polys_of(poly):
            items.append((pg, base, top, b["src"]))
    agree = np.array(agree)
    print(f"PLATEAU bottom vs rendered ground: median {np.median(agree):+.2f} m, "
          f"|d|<1 m: {(np.abs(agree) < 1).mean() * 100:.1f} %, |d|<2.5 m: {(np.abs(agree) < 2.5).mean() * 100:.1f} %")

    # merge into REGIONS x REGIONS meshes
    bundle = Bundle()
    total_tris = 0
    cx = np.array([it[0].centroid.x for it in items])
    cy = np.array([it[0].centroid.y for it in items])
    ri = np.clip(((cx - G.xmin) / (G.xmax - G.xmin) * REGIONS).astype(int), 0, REGIONS - 1)
    rj = np.clip(((G.ymax - cy) / (G.ymax - G.ymin) * REGIONS).astype(int), 0, REGIONS - 1)
    heights = []
    for j in range(REGIONS):
        for i in range(REGIONS):
            P, N, T, off = [], [], [], 0
            for k in np.where((ri == i) & (rj == j))[0]:
                pg, base, top, _ = items[k]
                p, n, t = extrude(pg, base, top, G)
                if len(t) == 0:
                    continue
                P.append(p)
                N.append(n)
                T.append(t + off)
                off += len(p)
                heights.append(top - base)
            if not P:
                continue
            pos = np.vstack(P)
            tri = np.vstack(T)
            total_tris += len(tri)
            bundle.add_mesh(f"r{i}{j}", pos, tri, normals=np.vstack(N))
    desc = bundle.write(ASSETS / "buildings.bin")
    heights = np.array(heights)
    stats = {"plateau": len(plateau), "osm_fallback": len(osm), "parts": len(items), "triangles": int(total_tris),
             "height_median_m": round(float(np.median(heights)), 1), "height_max_m": round(float(heights.max()), 1),
             "plateau_ground_agreement_median_m": round(float(np.median(agree)), 2),
             "plateau_ground_within_1m_pct": round(float((np.abs(agree) < 1).mean() * 100), 1)}
    print(stats, f"{desc['bytes'] / 1e6:.2f} MB")
    save_json(PROCESSED / "buildings.json", {"asset": desc, "stats": stats,
                                            "sources": ["PLATEAU 仙台市 2024 (LOD1)", "OpenStreetMap (fallback)"]})


if __name__ == "__main__":
    main()
