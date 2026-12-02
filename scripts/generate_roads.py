"""Roads (draped ribbons) and bridges (independent deck meshes) from OSM.

Roads
  * highway=* ways, excluding tunnels / underground (layer < 0) / covered.
  * width: `width` tag > `lanes` x 3.25 m + 1.5 m > default by class.
  * ribbon sampled every 3 m; each edge vertex takes the height of the
    *rendered* terrain mesh (high level) at its own position + 0.15 m, so the
    road follows cuts, fills and cross-slopes of the terrain.

Bridges (bridge=* on highway/railway)
  * deck independent of the terrain: height interpolated linearly between the
    two ends (where it meets the draped approach roads), raised where needed to
    keep clearance over the ground (1 m), over water (2.5 m above the estimated
    water level) and over crossed roads/railways (4.7 m), with smoothing.
  * deck slab 1.0 m thick with side faces.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString, box
from shapely.strtree import STRtree

from common import ASSETS, PROCESSED, save_json
from geo_grid import Grid, osm_elements, way_xy
from meshio import Bundle, orient_up

STEP = 3.0
LIFT = 0.15
DECK_T = 1.0
REGIONS = 2
WIDTH = {"motorway": 20, "trunk": 16, "primary": 14, "secondary": 11, "tertiary": 8, "unclassified": 5,
         "residential": 5, "living_street": 4, "service": 3.5, "pedestrian": 4, "track": 3, "footway": 2,
         "path": 1.6, "cycleway": 2, "steps": 2, "bridleway": 2, "busway": 7,
         "motorway_link": 7, "trunk_link": 7, "primary_link": 6, "secondary_link": 6, "tertiary_link": 5}
RAIL_WIDTH = {"subway": 9.0, "rail": 6.0, "light_rail": 6.0}
SKIP = {"proposed", "construction", "platform", "corridor", "elevator", "bus_stop", "rest_area", "services",
        "raceway", "abandoned", "razed", "via_ferrata"}


def parse_width(tags, cls):
    for k in ("width", "est_width"):
        if k in tags:
            try:
                return float(str(tags[k]).replace("m", "").replace(",", ".").split(";")[0])
            except ValueError:
                pass
    if "lanes" in tags and cls not in ("footway", "path", "cycleway", "steps"):
        try:
            return float(tags["lanes"]) * 3.25 + 1.5
        except ValueError:
            pass
    return WIDTH.get(cls, 4.0)


def ribbon_edges(c, w):
    """Left/right offset polylines with mitred joins."""
    d = np.diff(c, axis=0)
    L = np.linalg.norm(d, axis=1, keepdims=True)
    t = d / np.maximum(L, 1e-9)
    nseg = np.stack([-t[:, 1], t[:, 0]], 1)
    n = np.vstack([nseg[:1], nseg[:-1] + nseg[1:], nseg[-1:]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    # miter length
    cosv = np.ones(len(c))
    cosv[1:-1] = np.clip((nseg[:-1] * n[1:-1]).sum(1), 0.5, 1.0)
    off = n * (w / 2) / cosv[:, None]
    return c + off, c - off


def strip(Lp, Rp, hL, hR):
    m = len(Lp)
    pos = np.vstack([np.column_stack([Lp[:, 0], hL, Lp[:, 1]]), np.column_stack([Rp[:, 0], hR, Rp[:, 1]])])
    q = np.arange(m - 1)
    tri = np.concatenate([np.stack([q, q + m, q + 1], 1), np.stack([q + 1, q + m, q + m + 1], 1)])
    return pos, tri


def build_roads(roads, sgrid, G, to_world, fname):
    def hs(x, y):
        c, r = G.to_grid(x, y)
        return ndimage.map_coordinates(sgrid, [np.atleast_1d(r), np.atleast_1d(c)], order=1, mode="nearest")

    parts = []  # (pos world, tri, centroid plane)
    total_len = 0.0
    for r in roads:
        for g in getattr(r["geom"], "geoms", [r["geom"]]):
            if g.length < 0.5:
                continue
            total_len += g.length
            c = np.array(shapely.segmentize(g, STEP).coords)
            Lp, Rp = ribbon_edges(c, r["w"])
            hL = hs(Lp[:, 0], Lp[:, 1]) + LIFT
            hR = hs(Rp[:, 0], Rp[:, 1]) + LIFT
            pos, tri = strip(to_world(Lp), to_world(Rp), hL, hR)
            parts.append((pos, tri, c.mean(0)))
    bundle = Bundle()
    tri_total = 0
    for j in range(REGIONS):
        for i in range(REGIONS):
            P, T, off = [], [], 0
            for pos, tri, cen in parts:
                ii = min(int((cen[0] - G.xmin) / (G.xmax - G.xmin) * REGIONS), REGIONS - 1)
                jj = min(int((G.ymax - cen[1]) / (G.ymax - G.ymin) * REGIONS), REGIONS - 1)
                if (ii, jj) != (i, j):
                    continue
                P.append(pos)
                T.append(tri + off)
                off += len(pos)
            if not P:
                continue
            pos = np.vstack(P)
            tri = orient_up(pos, np.vstack(T))
            tri_total += len(tri)
            bundle.add_mesh(f"r{i}{j}", pos, tri, normals=np.tile([0, 1, 0], (len(pos), 1)))
    return bundle.write(ASSETS / fname), tri_total, total_len


def main():
    G = Grid()
    surf = np.load(PROCESSED / "terrain_high_surface.npy").astype(np.float64)
    wlev = np.load(PROCESSED / "water_level.npy").astype(np.float64)
    wmask = ~np.isnan(wlev)
    wfill = np.where(wmask, wlev, -1e9)
    el = osm_elements()
    frame = box(G.xmin, G.ymin, G.xmax, G.ymax)

    def hs(x, y):
        c, r = G.to_grid(x, y)
        return ndimage.map_coordinates(surf, [np.atleast_1d(r), np.atleast_1d(c)], order=1, mode="nearest")

    def water_at(x, y):
        c, r = G.to_grid(x, y)
        ri = np.clip(np.round(r).astype(int), 0, G.ny - 1)
        ci = np.clip(np.round(c).astype(int), 0, G.nx - 1)
        return wfill[ri, ci]

    def to_world(p):
        x, z = G.to_world(p[:, 0], p[:, 1])
        return np.stack([x, z], 1)

    roads, bridges, ground_lines = [], [], []
    for e in el:
        if e["type"] != "way" or "geometry" not in e:
            continue
        t = e.get("tags", {})
        hw = t.get("highway")
        rw = t.get("railway")
        if not hw and rw not in RAIL_WIDTH:
            continue
        if hw in SKIP or t.get("area") == "yes":
            continue
        layer = t.get("layer", "0")
        try:
            layer_v = float(layer.split(";")[0])
        except ValueError:
            layer_v = 0
        if t.get("tunnel") in ("yes", "building_passage", "culvert") or layer_v < 0 or t.get("covered") == "yes" \
                or t.get("indoor") == "yes" or t.get("location") == "underground":
            continue
        xy = way_xy(e)
        if len(xy) < 2:
            continue
        geom = LineString(xy).intersection(frame)
        if geom.is_empty:
            continue
        is_bridge = t.get("bridge") not in (None, "no")
        if hw:
            w = parse_width(t, hw)
        else:
            if not is_bridge:
                continue  # rails on the ground are not drawn
            w = RAIL_WIDTH[rw]
        rec = {"geom": geom, "w": w, "tags": t, "layer": layer_v, "id": e["id"], "cls": hw or rw}
        if is_bridge:
            bridges.append(rec)
        else:
            roads.append(rec)
            ground_lines.append(LineString(xy))
    print(f"roads {len(roads)}, bridges {len(bridges)}")

    # ------------------------------------------------------------ roads (one set per terrain level)
    surf_low = np.load(PROCESSED / "terrain_low_surface.npy").astype(np.float64)
    road_descs = {}
    for level, sgrid in (("high", surf), ("low", surf_low)):
        rdesc, tri_total, total_len = build_roads(roads, sgrid, G, to_world, f"roads{'' if level == 'high' else '_low'}.bin")
        road_descs[level] = rdesc
        print(f"roads[{level}]: {tri_total} triangles, {rdesc['bytes'] / 1e6:.2f} MB, {total_len / 1000:.1f} km")
    rdesc = road_descs["high"]

    # ------------------------------------------------------------ bridges
    crossing_tree = STRtree(ground_lines)
    P, N, T, off = [], [], [], 0
    report = []
    for b in bridges:
        for g in getattr(b["geom"], "geoms", [b["geom"]]):
            if g.length < 2:
                continue
            c = np.array(shapely.segmentize(g, 2.0).coords)
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
            Ltot = s[-1]
            h0, h1 = hs(c[[0, -1], 0], c[[0, -1], 1]) + LIFT
            lin = h0 + (h1 - h0) * s / max(Ltot, 1e-6)
            ground = hs(c[:, 0], c[:, 1])
            req = ground + 1.0
            wl = water_at(c[:, 0], c[:, 1])
            req = np.maximum(req, wl + 2.5)
            # crossings with roads/rails on the ground
            for k in crossing_tree.query(g, predicate="intersects"):
                ip = g.intersection(ground_lines[k])
                for q in getattr(ip, "geoms", [ip]):
                    if q.geom_type != "Point":
                        continue
                    dq = np.hypot(c[:, 0] - q.x, c[:, 1] - q.y)
                    near = dq < 8
                    if near.any() and dq.min() > 0 and (s[np.argmin(dq)] > 6 and s[np.argmin(dq)] < Ltot - 6):
                        req[near] = np.maximum(req[near], ground[near] + 4.7 + DECK_T)
            # keep the ends at the approach level; elsewhere satisfy clearance, smooth
            req[[0, -1]] = lin[[0, -1]]
            need = np.maximum(lin, req)
            k = max(3, int(12 / 2.0))
            need = ndimage.maximum_filter1d(need, k, mode="nearest")
            need = ndimage.uniform_filter1d(need, k, mode="nearest")
            deck = np.maximum(need, lin)
            deck[[0, -1]] = lin[[0, -1]]
            w = b["w"] + (1.0 if b["tags"].get("highway") in ("trunk", "primary", "secondary", "tertiary") else 0.0)
            Lp, Rp = ribbon_edges(c, w)
            Lw, Rw = to_world(Lp), to_world(Rp)
            m = len(c)
            # top, bottom, left side, right side (flat-ish normals per face)
            faces = [
                (Lw, Rw, deck, deck, (0, 1, 0)),
                (Rw, Lw, deck - DECK_T, deck - DECK_T, (0, -1, 0)),
            ]
            for A, B, ha, hb, nn in faces:
                pos, tri = strip(A, B, ha, hb)
                if nn[1] < 0:
                    tri = tri[:, [0, 2, 1]]
                P.append(pos)
                N.append(np.tile(nn, (len(pos), 1)))
                T.append(orient_up(pos, tri) + off if nn[1] > 0 else tri + off)
                off += len(pos)
            for E, sign in ((Lw, 1), (Rw, -1)):
                top = np.column_stack([E[:, 0], deck, E[:, 1]])
                bot = np.column_stack([E[:, 0], deck - DECK_T, E[:, 1]])
                pos = np.vstack([top, bot])
                q = np.arange(m - 1)
                tri = np.concatenate([np.stack([q, q + m, q + 1], 1), np.stack([q + 1, q + m, q + m + 1], 1)])
                d = np.gradient(E, axis=0)
                nrm = np.column_stack([-d[:, 1], np.zeros(m), d[:, 0]]) * sign
                nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
                # ensure outward winding
                a, bb, cc = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
                fn = np.cross(bb - a, cc - a)
                nn2 = np.vstack([nrm, nrm])[tri[:, 0]]
                flip = (fn * nn2).sum(1) < 0
                tri[flip] = tri[flip][:, [0, 2, 1]]
                P.append(pos)
                N.append(np.vstack([nrm, nrm]))
                T.append(tri + off)
                off += len(pos)
            name = b["tags"].get("name") or b["tags"].get("bridge:name") or ""
            mid = (s > 0.15 * Ltot) & (s < 0.85 * Ltot)
            clear_w = float(np.nanmax(deck - DECK_T - np.where(wl > -1e8, wl, np.nan))) if (wl > -1e8).any() else None
            report.append({"osm_id": b["id"], "name": name, "class": b["cls"], "length_m": round(float(Ltot), 1),
                           "width_m": round(float(w), 1), "deck_end_m": [round(float(deck[0]), 2), round(float(deck[-1]), 2)],
                           "deck_max_m": round(float(deck.max()), 2),
                           "min_clearance_over_ground_m_interior": round(float((deck - DECK_T - ground)[mid].min()), 2) if mid.any() else None,
                           "max_clearance_over_water_m": None if clear_w is None else round(clear_w, 2),
                           "over_water": bool((wl > -1e8).any())})
    bb = Bundle()
    if P:
        pos = np.vstack(P)
        tri = np.vstack(T)
        bb.add_mesh("bridges", pos, tri, normals=np.vstack(N))
    bdesc = bb.write(ASSETS / "bridges.bin")
    print(f"bridges: {sum(len(t) for t in T)} triangles")
    for r in report:
        if r["over_water"] or r["name"]:
            print("  ", r)
    save_json(PROCESSED / "roads.json", {"asset": rdesc, "triangles": int(sum(m["indexCount"] for m in rdesc["meshes"]) // 3),
                                         "length_km": round(total_len / 1000, 2)})
    save_json(PROCESSED / "roads_low.json", {"asset": road_descs["low"]})
    save_json(PROCESSED / "bridges.json", {"asset": bdesc, "bridges": report})


if __name__ == "__main__":
    main()
