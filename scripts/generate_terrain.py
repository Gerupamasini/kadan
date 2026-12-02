"""Adaptive terrain mesh + heightmap from the merged 1 m DEM.

Pipeline (per quality level)
 1. Full-resolution grid mesh of the 1 m DEM (every DEM node is a vertex).
 2. Quadric edge-collapse simplification (pyfqmr) on a copy whose heights are
    compressed by K_VERT. With heights compressed, the quadric (perpendicular)
    distance becomes ~K_VERT x vertical error on *all* slopes, so steep cliffs
    are not under-weighted, and any 2-D fold-over shows up as a normal flip,
    which the simplifier rejects. The result is an anisotropic, feature-aligned
    triangulation (long thin triangles along scarps, banks, road cuts).
 3. L-infinity repair: every DEM node is rasterised against the mesh; inside
    each triangle whose worst node error exceeds TOL that node is inserted
    (triangle split, or edge split when it lies on an edge) until
    max |mesh - DEM| <= TOL at every DEM node. Vertex positions are never
    interpolated finer than the DEM: inserted vertices are DEM nodes.
 4. Area-weighted vertex normals computed on the global mesh, then the mesh is
    split into CHUNKS x CHUNKS tiles by triangle centroid. Shared border
    vertices are duplicated with identical position and normal, so there are
    no cracks and no lighting seams.

Also writes heightmap.bin (2 m grid, uint16) for collision / ground following.
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np
import pyfqmr

from common import ASSETS, PROCESSED, load_json, save_json
from geo_grid import Grid
from meshio import Bundle, vertex_normals

K_VERT = 0.1
LEVELS = {
    # name: (pyfqmr target triangles, L-inf tolerance m)
    "high": (116000, 0.5),
    "low": (34000, 1.5),
}
# tighter tolerance on stone walls / exposed cliffs (tolerance_map.npy from
# generate_materials.py): keeps their shape at the full DEM resolution
FEATURE_TOL = {"high": 0.2, "low": 0.75}
CHUNKS = 4
HM_RES = 2.0


def full_grid_mesh(H):
    ny, nx = H.shape
    gr, gc = np.mgrid[0:ny, 0:nx]
    V = np.stack([gc.ravel().astype(np.float64), H.ravel().astype(np.float64), gr.ravel().astype(np.float64)], 1)
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    F = np.concatenate([np.stack([i, i + nx, i + 1], 1), np.stack([i + 1, i + nx, i + nx + 1], 1)])
    return V, F


def rasterise(v, f, H):
    """For every DEM node inside a triangle: (node row, col, tri id, barycentrics, abs error)."""
    ny, nx = H.shape
    x, y, h = v[:, 0], v[:, 2], v[:, 1]
    A, B, C = f[:, 0], f[:, 1], f[:, 2]
    x0 = np.floor(np.minimum(np.minimum(x[A], x[B]), x[C])).astype(np.int64)
    x1 = np.ceil(np.maximum(np.maximum(x[A], x[B]), x[C])).astype(np.int64)
    y0 = np.floor(np.minimum(np.minimum(y[A], y[B]), y[C])).astype(np.int64)
    y1 = np.ceil(np.maximum(np.maximum(y[A], y[B]), y[C])).astype(np.int64)
    w = x1 - x0 + 1
    n = w * (y1 - y0 + 1)
    out = []
    CH = 150000
    for s in range(0, len(f), CH):
        tid = np.arange(s, min(s + CH, len(f)))
        nn = n[tid]
        rep = np.repeat(tid, nn)
        k = np.arange(nn.sum()) - np.repeat(np.cumsum(nn) - nn, nn)
        px = x0[rep] + k % w[rep]
        py = y0[rep] + k // w[rep]
        ax, ay, bx, by, cx, cy = x[A[rep]], y[A[rep]], x[B[rep]], y[B[rep]], x[C[rep]], y[C[rep]]
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        d = np.where(np.abs(d) < 1e-12, 1e-12, d)
        l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / d
        l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / d
        l3 = 1 - l1 - l2
        e = -1e-9
        ins = (l1 >= e) & (l2 >= e) & (l3 >= e) & (px >= 0) & (px < nx) & (py >= 0) & (py < ny)
        px, py, rep, l1, l2, l3 = px[ins], py[ins], rep[ins], l1[ins], l2[ins], l3[ins]
        zi = l1 * h[A[rep]] + l2 * h[B[rep]] + l3 * h[C[rep]]
        out.append((py, px, rep, np.stack([l1, l2, l3], 1), np.abs(zi - H[py, px]), zi))
    cat = lambda i: np.concatenate([o[i] for o in out])  # noqa: E731
    return cat(0), cat(1), cat(2), cat(3), cat(4), cat(5)


def node_error(v, f, H):
    """abs error per DEM node, and the mesh surface height sampled at every DEM node."""
    r, c, t, _, e, zi = rasterise(v, f, H)
    err = np.full(H.shape, np.nan)
    np.fmax.at(err, (r, c), e)
    surf = np.full(H.shape, np.nan)
    surf[r, c] = zi
    return err, surf


def repair(v, f, H, tol, log=print):
    """Insert worst DEM nodes until error <= tol at every node (planar splits only).
    ``tol`` is a scalar or a per-node array (same shape as H)."""
    tol_arr = np.broadcast_to(np.asarray(tol, np.float64), H.shape)
    v = v.copy()
    f = f.copy()
    for it in range(200):
        r, c, t, bc, e, _ = rasterise(v, f, H)
        bad = e > tol_arr[r, c] + 1e-6
        if not bad.any():
            log(f"    repair pass {it}: max error {e.max():.3f} m, all nodes within tolerance")
            break
        rb, cb, tb, bcb, eb = r[bad], c[bad], t[bad], bc[bad], e[bad]
        order = np.lexsort((-eb, tb))  # per triangle, highest error first
        tb, rb, cb, bcb, eb = tb[order], rb[order], cb[order], bcb[order], eb[order]
        first = np.r_[True, tb[1:] != tb[:-1]]
        tb, rb, cb, bcb, eb = tb[first], rb[first], cb[first], bcb[first], eb[first]
        # skip candidates that coincide with an existing vertex (cannot improve by splitting)
        minbc = bcb.min(1)
        on_edge = minbc < 1e-7
        n_on_vertex = (np.sort(bcb, 1)[:, 1] < 1e-7)
        tb, rb, cb, bcb, eb, on_edge = (a[~n_on_vertex] for a in (tb, rb, cb, bcb, eb, on_edge))

        nv0 = len(v)
        new_v = []
        new_f = []
        dead = np.zeros(len(f), bool)
        busy = np.zeros(len(f), bool)
        busy[tb[~on_edge]] = True
        nv = len(v)
        # interior splits (vectorised)
        ii = ~on_edge
        if ii.any():
            T = f[tb[ii]]
            idx = nv + np.arange(ii.sum())
            new_v.append(np.stack([cb[ii].astype(float), H[rb[ii], cb[ii]], rb[ii].astype(float)], 1))
            new_f += [np.stack([T[:, 0], T[:, 1], idx], 1), np.stack([T[:, 1], T[:, 2], idx], 1),
                      np.stack([T[:, 2], T[:, 0], idx], 1)]
            dead[tb[ii]] = True
            nv += len(idx)
        # edge splits (rare) -- need the neighbour across the edge
        if on_edge.any():
            edge_map = {}
            for k, (a, b, cc) in enumerate(f):
                for p, q in ((a, b), (b, cc), (cc, a)):
                    edge_map.setdefault((min(p, q), max(p, q)), []).append(k)
            for j in np.where(on_edge)[0]:
                tri = tb[j]
                if busy[tri]:
                    continue
                a, b, cc = f[tri]
                opp = int(np.argmin(bcb[j]))  # vertex opposite to the edge containing the point
                ea, eb_ = [(b, cc), (cc, a), (a, b)][opp]
                nbrs = [k for k in edge_map.get((min(ea, eb_), max(ea, eb_)), []) if k != tri]
                if any(busy[k] for k in nbrs):
                    continue
                pid = nv
                nv += 1
                new_v.append(np.array([[cb[j], H[rb[j], cb[j]], rb[j]]], float))
                for k in [tri] + nbrs:
                    busy[k] = True
                    dead[k] = True
                    tv = list(f[k])
                    # split triangle k along edge (ea, eb_) keeping its winding
                    for s in range(3):
                        p, q = tv[s], tv[(s + 1) % 3]
                        if {p, q} == {ea, eb_}:
                            o = tv[(s + 2) % 3]
                            new_f.append(np.array([[p, pid, o], [pid, q, o]]))
                            break
        v = np.vstack([v] + new_v) if new_v else v
        f = np.vstack([f[~dead]] + new_f) if new_f else f
        log(f"    repair pass {it}: worst {e.max():.2f} m, {int(bad.sum())} nodes > tol, "
            f"inserted {nv - nv0} -> {len(f)} triangles")
    return v, f


def build_level(name, target, tol, H, G: Grid, V, F):
    Vs = V.copy()
    Vs[:, 1] *= K_VERT
    # The input grid is consistently oriented, so any triangle whose 2-D signed
    # area has the minority sign is a fold-over. Retry with a nudged target
    # until the planar triangulation is valid (no fold-overs, no slivers of 0 area).
    for attempt in range(20):
        t0 = time.time()
        tgt = target + attempt * 300
        s = pyfqmr.Simplify()
        s.setMesh(Vs, F)
        s.simplify_mesh(target_count=tgt, aggressiveness=7, preserve_border=True, verbose=0)
        v, f, _ = s.getMesh()
        v = v.astype(np.float64).copy()
        f = f.astype(np.int64).copy()
        v[:, 1] /= K_VERT
        a = (v[f[:, 1], 0] - v[f[:, 0], 0]) * (v[f[:, 2], 2] - v[f[:, 0], 2]) - \
            (v[f[:, 2], 0] - v[f[:, 0], 0]) * (v[f[:, 1], 2] - v[f[:, 0], 2])
        folds = int(min((a > 0).sum(), (a < 0).sum()))
        degenerate = int((np.abs(a) < 1e-9).sum())
        print(f"  [{name}] QEM target {tgt} -> {len(f)} tris ({time.time() - t0:.1f}s); "
              f"fold-overs {folds}, degenerate {degenerate}")
        if folds == 0 and degenerate == 0:
            break
    else:
        raise SystemExit("could not obtain a fold-free simplification")
    tol_map = np.full(H.shape, tol)
    tpath = PROCESSED / "tolerance_map.npy"
    if tpath.exists():
        feat = np.load(tpath) < 0.5
        tol_map[feat] = min(FEATURE_TOL[name], tol)
        print(f"  [{name}] feature tolerance {FEATURE_TOL[name]} m on {int(feat.sum())} nodes")
    else:
        feat = np.zeros(H.shape, bool)
    v, f = repair(v, f, H, tol_map, log=print)
    err, surf = node_error(v, f, H)
    np.save(PROCESSED / f"terrain_{name}_surface.npy", surf.astype(np.float32))
    stats = {"triangles": int(len(f)), "vertices": int(len(v)), "tolerance_m": tol,
             "max_error_m": round(float(np.nanmax(err)), 3), "rmse_m": round(float(np.sqrt(np.nanmean(err ** 2))), 3),
             "p99_m": round(float(np.nanpercentile(err, 99)), 3), "uncovered_nodes": int(np.isnan(err).sum())}
    if feat.any():
        stats.update({"feature_tolerance_m": min(FEATURE_TOL[name], tol), "feature_nodes": int(feat.sum()),
                      "feature_max_error_m": round(float(np.nanmax(err[feat])), 3),
                      "feature_rmse_m": round(float(np.sqrt(np.nanmean(err[feat] ** 2))), 3)})
    print(f"  [{name}] final {stats}")

    # to world coordinates (X east, Y up, Z south)
    px, py = G.to_plane(v[:, 0], v[:, 2])
    wx, wz = G.to_world(px, py)
    pos = np.stack([wx, v[:, 1], wz], 1)
    # winding: CCW seen from +Y. (col,row)->(x,z) is a pure translation/scale with
    # the same handedness, so fix orientation in world space directly
    from meshio import orient_up
    f = orient_up(pos, f)
    nrm = vertex_normals(pos, f)

    # chunking by centroid
    cen = pos[f].mean(1)
    x0, x1 = pos[:, 0].min(), pos[:, 0].max()
    z0, z1 = pos[:, 2].min(), pos[:, 2].max()
    ci = np.clip(((cen[:, 0] - x0) / (x1 - x0) * CHUNKS).astype(int), 0, CHUNKS - 1)
    cj = np.clip(((cen[:, 2] - z0) / (z1 - z0) * CHUNKS).astype(int), 0, CHUNKS - 1)
    bundle = Bundle()
    for j in range(CHUNKS):
        for i in range(CHUNKS):
            sel = f[(ci == i) & (cj == j)]
            if len(sel) == 0:
                continue
            used, inv = np.unique(sel, return_inverse=True)
            bundle.add_mesh(f"{i}_{j}", pos[used], inv.reshape(-1, 3), normals=nrm[used])
    desc = bundle.write(ASSETS / "terrain" / f"terrain_{name}.bin")
    desc["file"] = f"terrain/terrain_{name}.bin"
    desc.update(stats)
    np.save(PROCESSED / f"terrain_{name}_err.npy", err.astype(np.float32))
    return desc


def write_heightmap(G: Grid, H, water_mask, water_level):
    """2 m grid, uint16 = cm above base; bit 15 flags water (value = water level)."""
    step = int(HM_RES / G.res)
    sub = H[::step, ::step].astype(np.float64)
    wm = water_mask[::step, ::step]
    wl = water_level[::step, ::step]
    surf = np.where(wm, np.maximum(sub, wl), sub)
    base = math.floor(float(surf.min()))
    cm = np.round((surf - base) * 100).astype(np.int64)
    assert cm.max() < 0x8000
    enc = (cm | np.where(wm, 0x8000, 0)).astype(np.uint16)
    (ASSETS / "heightmap.bin").write_bytes(enc.tobytes())
    nz, nx = sub.shape
    x0, z0 = G.to_world(G.xmin, G.ymax)
    return {"file": "heightmap.bin", "nx": int(nx), "nz": int(nz), "res": HM_RES, "x0": float(x0), "z0": float(z0),
            "base": base, "scale": 0.01, "water_flag_bit": 15,
            "note": "ground = DEM (DEM1A, gaps DEM5A/DEM10B); over water = water-surface level"}


def main():
    G = Grid()
    H = np.load(PROCESSED / "dem_filled.npy").astype(np.float64)
    print(f"DEM {H.shape[1]} x {H.shape[0]} nodes ({G.res} m)")
    V, F = full_grid_mesh(H)
    levels = sys.argv[1:] or list(LEVELS)
    out = {}
    tpath = PROCESSED / "terrain_levels.json"
    if tpath.exists():
        out = load_json(tpath)
    for name in levels:
        target, tol = LEVELS[name]
        out[name] = build_level(name, target, tol, H, G, V, F)
    save_json(tpath, out)

    # heightmap: needs water level grid
    wmask = np.load(PROCESSED / "water_mask.npy")
    wl = np.load(PROCESSED / "water_level.npy")
    hm = write_heightmap(G, H, wmask, wl)
    save_json(PROCESSED / "heightmap.json", hm)
    print("heightmap", hm)


if __name__ == "__main__":
    main()
