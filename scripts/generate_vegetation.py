"""Trees for the 写実 (realistic) map.

Data
 * canopy height: Meta/WRI 1 m canopy height model (fetch_canopy.py -> chm.npy)
 * crown positions and colours: GSI orthophoto (0.8 m)
 * exclusions: building footprints (PLATEAU/OSM via OSM polygons), water (+1 m),
   exposed rock / stone walls (materials mask) where steep or bare in the photo,
   and near-vertical faces (the canopy model smears crowns over cliff faces)

Method
 1. canopy = canopy height >= 3 m (smoothed 1 m), minus buildings, water and
    the cliff exclusions above
 2. crowns detected in the photo: local brightness maxima (sunlit crown tops)
    inside the canopy (window 2.4 m) -> tree positions (data)
 3. crown radius from height (allometric estimate r = 0.22 h + 1.5, 2..6 m);
    candidates closer than 0.75 r to a taller accepted tree are dropped
 4. canopy left uncovered by the crowns is filled in batches at the centres of
    the uncovered patches (distance-transform maxima) -> filler trees
    (positions estimated, height still from the canopy height model)
 5. per tree: height from the canopy height model, colour = mean photo colour
    of the crown (autumn colours / evergreens as photographed), crown form:
    conifer when the crown is dark evergreen green in the late-autumn photo,
    otherwise broadleaf (an inference from colour)

Output public/assets/vegetation.bin (struct of arrays, see `layout` in the
descriptor) + data/processed/vegetation.json. Within each of the CHUNKS x
CHUNKS chunks the trees are in a height-weighted random order, so the viewer
can draw a prefix of a far chunk (distance LOD: uniform thinning that keeps the
tall trees longest).
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from common import ASSETS, PROCESSED, load_json, save_json
from geo_grid import Grid, area_polygons, osm_elements

PHOTO_RES = 0.8
MIN_H = 3.0
CHUNKS = 3


def crown_radius(h):
    return np.clip(0.22 * h + 1.5, 2.0, 6.0)


def main():
    G = Grid()
    chm = ndimage.gaussian_filter(np.load(PROCESSED / "chm.npy").astype(np.float64), 1.0)
    surf = np.load(PROCESSED / "terrain_high_surface.npy").astype(np.float64)
    src = np.load(PROCESSED / "dem_source.npy")
    bld = G.rasterize([(e, h) for t, e, h in area_polygons(osm_elements(), lambda t: "building" in t)]) > 0
    water = ndimage.binary_dilation(np.load(PROCESSED / "water_mask.npy") | (src == 9), iterations=1)
    canopy = (chm >= MIN_H) & ~ndimage.binary_dilation(bld, iterations=1) & ~water
    # cliffs: keep the exposed strata / stone walls visible
    mat = np.asarray(Image.open(ASSETS / load_json(PROCESSED / "materials.json")["asset"]["file"]))
    assert mat.shape[:2] == canopy.shape
    hard = (mat[..., 0] > 100) | (mat[..., 1] > 100) | (mat[..., 2] > 100)
    dem = ndimage.gaussian_filter(np.load(PROCESSED / "dem_filled.npy").astype(np.float64), 1.5)
    gy, gx = np.gradient(dem)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    pg = np.load(PROCESSED / "photo_on_grid.npy").astype(np.float64)
    exg_g = (2 * pg[..., 1] - pg[..., 0] - pg[..., 2]) / (pg.sum(-1) + 1e-6)
    bare = (exg_g < 0.07) | (pg.mean(-1) > 95)
    cliff = (hard & ((slope > 45) | bare)) | (slope > 62)
    n_cliff = int((canopy & cliff).sum())
    canopy &= ~cliff

    # ---------------------------------------------------- 2. crowns in the photo
    photo = np.asarray(Image.open(PROCESSED / "photo_full.png")).astype(np.float32)
    Hp, Wp = photo.shape[:2]
    lum = ndimage.gaussian_filter(photo.mean(-1), 1.25)
    rad = 3
    fp = np.hypot(*np.mgrid[-rad:rad + 1, -rad:rad + 1]) <= rad
    peaks = lum >= ndimage.maximum_filter(lum, footprint=fp) - 1e-4
    lab, n = ndimage.label(peaks)
    cy, cx = np.array(ndimage.center_of_mass(peaks, lab, range(1, n + 1))).T
    # photo px -> DEM grid (col,row): texel centre (i+0.5)*0.8 m from the grid's west/north cell edge
    gcol = (cx + 0.5) * PHOTO_RES - 0.5
    grow = (cy + 0.5) * PHOTO_RES - 0.5
    ok = (gcol >= 0) & (gcol <= G.nx - 1) & (grow >= 0) & (grow <= G.ny - 1)
    gcol, grow = gcol[ok], grow[ok]
    inside = canopy[np.round(grow).astype(int), np.round(gcol).astype(int)]
    gcol, grow = gcol[inside], grow[inside]
    h = ndimage.map_coordinates(chm, [grow, gcol], order=1)
    order = np.argsort(-h)
    gcol, grow, h = gcol[order], grow[order], h[order]
    r = crown_radius(h)
    # 3. thin out: greedy by height
    acc_c, acc_r, acc_h, acc_rad = [], [], [], []
    cell = 3.0
    grid: dict[tuple[int, int], list[int]] = {}
    for i in range(len(h)):
        key = (int(gcol[i] // cell), int(grow[i] // cell))
        close = False
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for j in grid.get((key[0] + dx, key[1] + dy), ()):
                    if (acc_c[j] - gcol[i]) ** 2 + (acc_r[j] - grow[i]) ** 2 < (0.75 * r[i]) ** 2:
                        close = True
                        break
                if close:
                    break
            if close:
                break
        if close:
            continue
        grid.setdefault(key, []).append(len(acc_c))
        acc_c.append(gcol[i]); acc_r.append(grow[i]); acc_h.append(h[i]); acc_rad.append(r[i])
    n_photo = len(acc_c)

    # ---------------------------------------------------- 4. fill uncovered canopy
    def coverage(cols, rows, rads):
        img = Image.new("L", (G.nx, G.ny), 0)
        from PIL import ImageDraw
        dr = ImageDraw.Draw(img)
        for c_, r_, q in zip(cols, rows, rads):
            q *= 0.95
            dr.ellipse([c_ - q, r_ - q, c_ + q, r_ + q], fill=255)
        return np.array(img) > 0

    filler = 0
    for it in range(8):
        cov = coverage(acc_c, acc_r, acc_rad)
        unc = canopy & ~cov
        frac = unc.sum() / max(canopy.sum(), 1)
        if frac < 0.1:
            break
        dt = ndimage.distance_transform_edt(unc)
        mx = ndimage.maximum_filter(dt, size=5)
        cand = unc & (dt >= mx - 1e-6) & (dt >= 1.2)
        rr, cc = np.where(cand)
        if len(rr) == 0:
            break
        hh = chm[rr, cc]
        rq = np.clip(crown_radius(hh) * 1.12, 2.0, 6.5)   # filler crowns a little wider: fewer instances
        # keep candidates apart from each other (batch thinning)
        tree = cKDTree(np.stack([cc, rr], 1))
        keep = np.ones(len(rr), bool)
        for i in np.argsort(-dt[rr, cc]):
            if not keep[i]:
                continue
            for j in tree.query_ball_point([cc[i], rr[i]], 0.9 * rq[i]):
                if j != i:
                    keep[j] = False
        for i in np.where(keep)[0]:
            acc_c.append(float(cc[i])); acc_r.append(float(rr[i])); acc_h.append(float(hh[i])); acc_rad.append(float(rq[i]))
            filler += 1
        print(f"  fill pass {it}: uncovered {frac * 100:.1f} % -> +{keep.sum()} trees")
    cov = coverage(acc_c, acc_r, acc_rad)
    cover_frac = float((canopy & cov).sum() / max(canopy.sum(), 1))

    cols = np.array(acc_c); rows = np.array(acc_r); hs = np.array(acc_h); rads = np.array(acc_rad)
    # ---------------------------------------------------- 5. attributes
    # colour: mean photo colour over the inner crown (photo grid)
    pcx = (cols + 0.5) / PHOTO_RES - 0.5
    pcy = (rows + 0.5) / PHOTO_RES - 0.5
    rgb = np.zeros((len(cols), 3))
    for k in range(3):
        blur = ndimage.uniform_filter(photo[..., k], 5)
        rgb[:, k] = ndimage.map_coordinates(blur, [pcy, pcx], order=1)
    s = rgb.sum(1) + 1e-6
    exg = (2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2]) / s
    bright = rgb.mean(1)
    conifer = (exg > 0.04) & (bright < 72) & (hs >= 8)
    # base: rendered ground at the trunk, lowered by the drop across the trunk
    # half-width (0.1 r) on a slope so the billboard trunk never floats
    sgy, sgx = np.gradient(surf)
    grad = ndimage.map_coordinates(np.hypot(sgx, sgy), [rows, cols], order=1, mode="nearest")
    ys = ndimage.map_coordinates(surf, [rows, cols], order=1, mode="nearest") - np.minimum(0.1 * rads * grad, 1.2) - 0.05
    px, py = G.to_plane(cols, rows)
    wx, wz = G.to_world(px, py)

    # ---------------------------------------------------- pack (sorted into CHUNKS x CHUNKS for culling)
    ci = np.clip(((wx - wx.min()) / (np.ptp(wx) + 1e-6) * CHUNKS).astype(int), 0, CHUNKS - 1)
    cj = np.clip(((wz - wz.min()) / (np.ptp(wz) + 1e-6) * CHUNKS).astype(int), 0, CHUNKS - 1)
    chunk = cj * CHUNKS + ci
    # height-weighted random order inside each chunk (Efraimidis-Spirakis keys)
    rng = np.random.default_rng(7)
    key = -np.log(rng.random(len(hs))) / np.maximum(hs, 1.0) ** 1.5
    order = np.lexsort((key, chunk))
    wx, wz, ys, hs, rads, rgb, conifer, chunk = (a[order] for a in (wx, wz, ys, hs, rads, rgb, conifer, chunk))
    x0, z0, y0 = float(np.floor(wx.min())), float(np.floor(wz.min())), float(np.floor(ys.min()))
    step = 0.03   # 0.03 m x 65535 = 1966 m > extent of the area (1631 x 1701 m)
    assert max(np.ptp(wx), np.ptp(wz)) / step < 65535 and np.ptp(ys) / 0.01 < 65535
    arrays = {
        "x": np.round((wx - x0) / step).astype(np.uint16),
        "z": np.round((wz - z0) / step).astype(np.uint16),
        "y": np.round((ys - y0) / 0.01).astype(np.uint16),
        "h": np.clip(np.round(hs / 0.125), 0, 255).astype(np.uint8),
        "r": np.clip(np.round(rads / 0.05), 0, 255).astype(np.uint8),
        "rgb": np.clip(np.round(rgb), 0, 255).astype(np.uint8).reshape(-1),
        "type": conifer.astype(np.uint8),
    }
    out = bytearray()
    layout = {}
    for k, a in arrays.items():
        layout[k] = [len(out), str(a.dtype), int(a.size)]
        b = a.tobytes()
        out += b + b"\0" * ((-len(b)) % 4)
    (ASSETS / "vegetation.bin").write_bytes(bytes(out))
    ranges = []
    for c in range(CHUNKS * CHUNKS):
        idx = np.where(chunk == c)[0]
        if len(idx):
            ranges.append([int(idx[0]), int(len(idx))])
    desc = {"file": "vegetation.bin", "count": int(len(wx)), "bytes": len(out), "layout": layout,
            "offset": [x0, y0, z0], "xz_step": step, "y_step": 0.01, "h_step": 0.125, "r_step": 0.05,
            "chunks": ranges}
    stats = {"trees": int(len(wx)), "from_photo_crowns": n_photo, "filler": filler,
             "conifer_form": int(conifer.sum()), "canopy_area_m2": int(canopy.sum()),
             "canopy_removed_on_cliffs_m2": n_cliff,
             "canopy_covered_by_crowns_pct": round(cover_frac * 100, 1),
             "height_p50": round(float(np.median(hs)), 1), "height_p95": round(float(np.percentile(hs, 95)), 1),
             "bytes": len(out)}
    print(stats)
    save_json(PROCESSED / "vegetation.json", {"asset": desc, "stats": stats})


if __name__ == "__main__":
    main()
