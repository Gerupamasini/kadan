"""Hirose river / ponds: water-surface level, estimated riverbed, water meshes.

Water level (水面標高)
    Airborne LiDAR (DEM1A) has no returns from water, so DEM1A is no-data on
    the water surface. The DEM1A nodes immediately adjacent to that no-data
    region (≤ 3 m) are the shoreline, whose elevation approximates the water
    surface at survey time. Their elevations are binned by chainage along the
    OSM river centreline (waterway=river 広瀬川, flow direction), a low
    percentile is taken per 25 m bin, and a non-increasing (downstream)
    isotonic fit gives the water-surface profile. Ponds get a constant level.

Riverbed (河床)
    NOT measured. Under water the DEM is replaced by an explicitly *estimated*
    bed: level - min(MAX_DEPTH, BANK_SLOPE * distance_from_shore). These nodes
    get source code 9 ("estimated") and are reported as such.

Outputs
    data/processed/dem_filled.npy   DEM with estimated beds
    data/processed/dem_source.npy   updated (9 = estimated)
    data/processed/water.json       level profile + statistics
    public/assets/water.bin         water surfaces (river + ponds + streams)
"""
from __future__ import annotations

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from common import ASSETS, PROCESSED, save_json
from geo_grid import Grid, area_polygons, osm_elements, way_xy
from meshio import Bundle, orient_up

RIVER_NAME = "広瀬川"
CENTRELINE_WAYS = [60513437, 60515380]  # OSM waterway=river, joined in flow order
BIN_M = 25.0
EDGE_MAX_M = 3.0
LEVEL_PCTL = 10
MAX_DEPTH_RIVER = 1.0
MAX_DEPTH_POND = 0.5
BANK_SLOPE = 0.2  # 1:5
SURFACE_OVERLAP_M = 2.0  # water polygon grown under the banks; banks clip it via depth test


def isotonic_decreasing(y, w):
    """Pool-adjacent-violators for a non-increasing sequence."""
    blocks = []  # [value, weight, count]
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            v1, w1, c1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    out = []
    for v, _, c in blocks:
        out += [v] * c
    return np.array(out)


def centreline(elements):
    ways = {e["id"]: e for e in elements if e["type"] == "way"}
    parts = [way_xy(ways[i]) for i in CENTRELINE_WAYS if i in ways]
    line = parts[0]
    for p in parts[1:]:
        if np.allclose(line[-1], p[0]):
            line = np.vstack([line, p[1:]])
        elif np.allclose(line[0], p[-1]):
            line = np.vstack([p, line[1:]])
        else:
            raise SystemExit("centreline ways are not contiguous")
    ls = LineString(line)
    n = int(ls.length) + 1
    pts = np.array([ls.interpolate(d).coords[0] for d in np.linspace(0, ls.length, n)])
    ch = np.linspace(0, ls.length, n)
    return pts, ch


def mask_to_polygon(mask, G: Grid):
    """Union of per-row runs -> shapely polygon in plane coordinates (cell = node ± 0.5 m)."""
    boxes = []
    for r in np.where(mask.any(1))[0]:
        row = mask[r]
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        for s, e in zip(starts, ends):
            x0, y0 = G.to_plane(s - 0.5, r + 0.5)
            x1, y1 = G.to_plane(e - 0.5, r - 0.5)
            boxes.append(box(x0, y0, x1, y1))
    return unary_union(boxes)


def triangulate_polygon(poly):
    """Constrained Delaunay triangulation of a (multi)polygon -> (pts Nx2, tris Mx3)."""
    tris = shapely.constrained_delaunay_triangles(poly)
    coords, faces, lut = [], [], {}
    for t in tris.geoms:
        f = []
        for c in list(t.exterior.coords)[:3]:
            k = (round(c[0], 3), round(c[1], 3))
            if k not in lut:
                lut[k] = len(coords)
                coords.append(k)
            f.append(lut[k])
        faces.append(f)
    return np.array(coords), np.array(faces)


def main():
    G = Grid()
    el = osm_elements()
    dem = np.load(PROCESSED / "dem_merged.npy").astype(np.float64)
    src = np.load(PROCESSED / "dem_source.npy")
    measured = src == 1
    nodata = ~measured

    # ---------------------------------------------------------------- polygons
    river_polys = [(e, h) for t, e, h in area_polygons(
        el, lambda t: t.get("name") == RIVER_NAME and t.get("natural") == "water")]
    other_water = [(e, h) for t, e, h in area_polygons(
        el, lambda t: (t.get("natural") == "water" or t.get("landuse") in ("reservoir", "basin"))
        and t.get("name") != RIVER_NAME)]
    river_osm = G.rasterize(river_polys) > 0
    water_osm = G.rasterize(other_water) > 0

    lab, n = ndimage.label(nodata)
    comp_ids = np.arange(1, n + 1)
    ov_river = ndimage.sum(river_osm, lab, comp_ids)
    ov_water = ndimage.sum(water_osm, lab, comp_ids)
    sizes = ndimage.sum(np.ones_like(lab), lab, comp_ids)
    river_ids = [i for i, o in zip(comp_ids, ov_river) if o > 100]
    pond_ids = [i for i, o, s in zip(comp_ids, ov_water, sizes) if i not in river_ids and o > 0.3 * s]
    river_nd = np.isin(lab, river_ids)
    print(f"river no-data region {river_nd.sum()} m2 (OSM polygon {river_osm.sum()} m2, "
          f"IoU {(river_nd & river_osm).sum() / (river_nd | river_osm).sum():.3f}); ponds {len(pond_ids)}")

    # ---------------------------------------------------------------- level profile
    cl_pts, cl_ch = centreline(el)
    tree = cKDTree(cl_pts)
    dist_out = ndimage.distance_transform_edt(~river_nd)
    edge = measured & (dist_out <= EDGE_MAX_M) & (dist_out > 0)
    er, ec = np.where(edge)
    ex, ey = G.to_plane(ec, er)
    dd, ii = tree.query(np.stack([ex, ey], 1))
    ech = cl_ch[ii]
    ez = dem[er, ec]
    ok = dd < 80  # ignore shoreline far from the main channel
    ech, ez = ech[ok], ez[ok]

    # only the part of the centreline inside the study area
    inside = (cl_pts[:, 0] >= G.xmin) & (cl_pts[:, 0] <= G.xmax) & (cl_pts[:, 1] >= G.ymin) & (cl_pts[:, 1] <= G.ymax)
    ch0, ch1 = cl_ch[inside].min(), cl_ch[inside].max()
    bins = np.arange(np.floor(ch0 / BIN_M) * BIN_M, ch1 + BIN_M, BIN_M)
    centers, vals, wts = [], [], []
    for a, b in zip(bins[:-1], bins[1:]):
        sel = (ech >= a) & (ech < b)
        if sel.sum() < 15:
            continue
        centers.append((a + b) / 2)
        vals.append(np.percentile(ez[sel], LEVEL_PCTL))
        wts.append(np.sqrt(sel.sum()))
    centers, vals, wts = map(np.array, (centers, vals, wts))
    iso = isotonic_decreasing(vals, wts)
    # light smoothing (~75 m) of the monotone fit, then re-impose monotonicity
    k = np.ones(3) / 3
    sm = np.convolve(np.pad(iso, 1, mode="edge"), k, mode="valid")
    level_prof = isotonic_decreasing(sm, wts)
    resid = vals - level_prof
    print(f"level profile: {len(centers)} bins, {level_prof[0]:.2f} m -> {level_prof[-1]:.2f} m over "
          f"{centers[-1] - centers[0]:.0f} m (gradient {(level_prof[0] - level_prof[-1]) / (centers[-1] - centers[0]) * 1000:.2f} ‰); "
          f"bin residual RMS {np.sqrt(np.mean(resid ** 2)):.2f} m")

    def level_at(x, y):
        _, j = tree.query(np.stack([np.ravel(x), np.ravel(y)], 1))
        return np.interp(cl_ch[j], centers, level_prof)

    # ---------------------------------------------------------------- riverbed (estimated)
    filled = dem.copy()
    rr, rc = np.where(river_nd)
    rx, ry = G.to_plane(rc, rr)
    lvl = level_at(rx, ry)
    d_in = ndimage.distance_transform_edt(river_nd)[rr, rc]
    filled[rr, rc] = lvl - np.minimum(MAX_DEPTH_RIVER, BANK_SLOPE * d_in)
    src = src.copy()
    src[river_nd] = 9

    ponds = []
    pond_mask_all = np.zeros_like(river_nd)
    for pid in pond_ids:
        pm = lab == pid
        ring = measured & ndimage.binary_dilation(pm, iterations=3) & ~pm
        plev = float(np.percentile(dem[ring], LEVEL_PCTL)) if ring.any() else float(np.nanmedian(dem[pm]))
        dpm = ndimage.distance_transform_edt(pm)
        filled[pm] = plev - np.minimum(MAX_DEPTH_POND, BANK_SLOPE * dpm[pm])
        src[pm] = 9
        pond_mask_all |= pm
        r_, c_ = np.where(pm)
        cx, cy = G.to_plane(c_.mean(), r_.mean())
        ponds.append({"area_m2": int(pm.sum()), "level": round(plev, 2), "centre": [round(float(cx), 1), round(float(cy), 1)]})
    print("ponds:", ponds)
    wlev = np.full(dem.shape, np.nan, np.float32)
    wlev[rr, rc] = lvl
    for pid, info in zip(pond_ids, ponds):
        wlev[lab == pid] = info["level"]
    np.save(PROCESSED / "water_level.npy", wlev)
    np.save(PROCESSED / "dem_filled.npy", filled.astype(np.float32))
    np.save(PROCESSED / "dem_source.npy", src)
    np.save(PROCESSED / "water_mask.npy", river_nd | pond_mask_all)

    # ---------------------------------------------------------------- water meshes
    bundle = Bundle()
    frame = box(G.xmin, G.ymin, G.xmax, G.ymax)
    river_poly = unary_union([mask_to_polygon(river_nd, G)] + [Polygon(e, h) for e, h in river_polys])
    river_poly = river_poly.buffer(SURFACE_OVERLAP_M, join_style=2).buffer(0).intersection(frame)
    river_poly = river_poly.simplify(0.7, preserve_topology=True)
    # densify so the sloping level is represented (max edge 20 m)
    river_poly = shapely.segmentize(river_poly, 20.0)
    pts, tri = triangulate_polygon(river_poly)
    # add interior Steiner points on a 25 m lattice so long triangles follow the level profile
    xs = np.arange(G.xmin, G.xmax, 25.0)
    ys = np.arange(G.ymin, G.ymax, 25.0)
    XX, YY = np.meshgrid(xs, ys)
    cand = np.stack([XX.ravel(), YY.ravel()], 1)
    inner = river_poly.buffer(-3.0)
    keep = shapely.contains_xy(inner, cand[:, 0], cand[:, 1])
    if keep.any():
        from scipy.spatial import Delaunay
        allp = np.vstack([pts, cand[keep]])
        dl = Delaunay(allp)
        c = allp[dl.simplices].mean(1)
        ok = shapely.contains_xy(river_poly, c[:, 0], c[:, 1])
        pts, tri = allp, dl.simplices[ok]
        # drop unused vertices
        used = np.unique(tri)
        remap = -np.ones(len(pts), int)
        remap[used] = np.arange(len(used))
        pts, tri = pts[used], remap[tri]
    lv = level_at(pts[:, 0], pts[:, 1])
    wx, wz = G.to_world(pts[:, 0], pts[:, 1])
    pos = np.stack([wx, lv, wz], 1)
    tri = orient_up(pos, tri)
    bundle.add_mesh("river", pos, tri, normals=np.tile([0, 1, 0], (len(pos), 1)),
                    extra={"kind": "river"})
    print(f"river surface: {len(pos)} vertices, {len(tri)} triangles, area {river_poly.area:.0f} m2")

    # ponds (constant level)
    pp, pt, off = [], [], 0
    for pid, info in zip(pond_ids, ponds):
        poly = mask_to_polygon(lab == pid, G).buffer(1.0, join_style=2).simplify(0.5)
        p2, t2 = triangulate_polygon(poly)
        x, z = G.to_world(p2[:, 0], p2[:, 1])
        pp.append(np.stack([x, np.full(len(x), info["level"]), z], 1))
        pt.append(t2 + off)
        off += len(p2)
    if pp:
        pos = np.vstack(pp)
        tri = orient_up(pos, np.vstack(pt))
        bundle.add_mesh("ponds", pos, tri, normals=np.tile([0, 1, 0], (len(pos), 1)), extra={"kind": "pond"})

    # streams (waterway=stream/ditch/drain, not culverted) draped on the DEM as 2 m ribbons
    sp, stri, off = [], [], 0
    for e in el:
        t = e.get("tags", {})
        if e["type"] != "way" or t.get("waterway") not in ("stream", "ditch", "drain", "canal"):
            continue
        if t.get("tunnel") or t.get("layer", "0").startswith("-") or t.get("covered") == "yes":
            continue
        xy = way_xy(e)
        ls = LineString(xy).intersection(frame)
        if ls.is_empty or ls.length < 5:
            continue
        geoms = getattr(ls, "geoms", [ls])
        for g in geoms:
            if g.length < 5:
                continue
            g = shapely.segmentize(g, 3.0)
            c = np.array(g.coords)
            if len(c) < 2:
                continue
            tang = np.gradient(c, axis=0)
            tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
            nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
            w = 1.0 if t.get("waterway") == "stream" else 0.6
            L = c + nrm * w
            R = c - nrm * w
            hz = G.sample(filled, c[:, 0], c[:, 1]) + 0.12
            ring = np.vstack([L, R])
            hx, hzw = G.to_world(ring[:, 0], ring[:, 1])
            pos = np.stack([hx, np.concatenate([hz, hz]), hzw], 1)
            m = len(c)
            q = np.arange(m - 1)
            tris = np.concatenate([np.stack([q, q + m, q + 1], 1), np.stack([q + 1, q + m, q + m + 1], 1)])
            sp.append(pos)
            stri.append(tris + off)
            off += len(pos)
    if sp:
        pos = np.vstack(sp)
        tri = orient_up(pos, np.vstack(stri))
        bundle.add_mesh("streams", pos, tri, normals=np.tile([0, 1, 0], (len(pos), 1)), extra={"kind": "stream"})
        print(f"streams: {len(tri)} triangles")

    desc = bundle.write(ASSETS / "water.bin")
    save_json(PROCESSED / "water.json", {
        "method": "shoreline (DEM1A nodes within 3 m of the LiDAR no-data water area) "
                  f"P{LEVEL_PCTL} per {BIN_M:.0f} m chainage bin along OSM centreline, isotonic non-increasing fit",
        "profile_chainage_m": centers.round(1).tolist(), "profile_level_m": level_prof.round(2).tolist(),
        "raw_bin_level_m": vals.round(2).tolist(),
        "level_upstream_m": round(float(level_prof[0]), 2), "level_downstream_m": round(float(level_prof[-1]), 2),
        "river_nodata_area_m2": int(river_nd.sum()), "river_osm_area_m2": int(river_osm.sum()),
        "estimated_bed": {"max_depth_river_m": MAX_DEPTH_RIVER, "max_depth_pond_m": MAX_DEPTH_POND,
                          "bank_slope": BANK_SLOPE, "nodes": int((src == 9).sum()),
                          "note": "riverbed/pond bottom is NOT measured; synthetic shape below estimated water level"},
        "ponds": ponds, "asset": desc,
    })


if __name__ == "__main__":
    main()
