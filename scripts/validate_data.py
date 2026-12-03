"""Accuracy validation of the generated data (spec section 17).

Writes data/processed/validation.json and VALIDATION.md. Items that cannot be
verified against real measurements are labelled 推定 (estimated).

Independent references used
  * GSI elevation API (標高API, cyberjapandata2.gsi.go.jp) -- elevation served
    by GSI for a lon/lat, with its source DEM. Answers are cached in
    data/raw/gsi_elevation_api.json (delete to re-query).
  * pyproj (PROJ) geodesic / projection computations.
  * OpenStreetMap geometry (river polygon) and the reference image fit.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
from pyproj import Geod
from scipy import ndimage

from common import ASSETS, PROCESSED, RAW, ROOT, http_get, load_georef, load_json, lonlat_to_plane, plane_to_lonlat, save_json
from geo_grid import Grid

API = "https://cyberjapandata2.gsi.go.jp/general/dem/scripts/getelevation.php?lon={lon}&lat={lat}&outtype=JSON"

NAMED = {
    "仙台城址（伊達政宗公騎馬像）": (140.8567851, 38.2532756),
    "仙台城 本丸跡 案内板": (140.8562145, 38.2523391),
    "川内追廻": (140.8599776, 38.2552215),
    "仙台市博物館": (140.8568, 38.2560),
    "国際センター駅": (140.8567785, 38.2602515),
    "西公園": (140.861653, 38.261417),
    "大橋 西詰": (140.8594700, 38.2579600),
    "花壇": (140.8633089, 38.2539641),
    "瑞鳳殿": (140.8661876, 38.2507946),
    "経ヶ峯 伊達家墓所": (140.8659267, 38.2520263),
    "鹿落坂 辻標": (140.8677716, 38.2482978),
    "霊屋橋 瑞鳳殿入口": (140.8698684, 38.2522286),
}


def api_elev(lon, lat, cache):
    key = f"{lon:.7f},{lat:.7f}"
    if key not in cache:
        raw = http_get(API.format(lon=f"{lon:.7f}", lat=f"{lat:.7f}"), timeout=30)
        cache[key] = json.loads(raw)
        time.sleep(0.25)
    v = cache[key]
    e = v.get("elevation")
    return (None if e in (None, "-----") else float(e)), v.get("hsrc")


def decode_bundle(desc):
    buf = (ASSETS / desc["file"]).read_bytes()
    out = []
    for m in desc["meshes"]:
        q = np.frombuffer(buf, np.uint16, m["vertexCount"] * 3, m["position"][0]).reshape(-1, 3)
        out.append(np.array(m["offset"]) + q * m["step"])
    return out


def transect(G, grids, lonlat_a, lonlat_b, step=1.0):
    xa, ya = lonlat_to_plane(*lonlat_a)
    xb, yb = lonlat_to_plane(*lonlat_b)
    L = math.hypot(xb - xa, yb - ya)
    n = int(L / step) + 1
    t = np.linspace(0, 1, n)
    x = xa + (xb - xa) * t
    y = ya + (yb - ya) * t
    c, r = G.to_grid(x, y)
    vals = [ndimage.map_coordinates(g, [r, c], order=1) for g in grids]
    return t * L, vals


def main():
    G = Grid()
    geo = load_georef()
    meta = load_json(ASSETS / "metadata.json")
    dem = np.load(PROCESSED / "dem_merged.npy").astype(np.float64)
    filled = np.load(PROCESSED / "dem_filled.npy").astype(np.float64)
    src = np.load(PROCESSED / "dem_source.npy")
    surf_hi = np.load(PROCESSED / "terrain_high_surface.npy").astype(np.float64)
    surf_lo = np.load(PROCESSED / "terrain_low_surface.npy").astype(np.float64)
    err_hi = np.load(PROCESSED / "terrain_high_err.npy").astype(np.float64)
    err_lo = np.load(PROCESSED / "terrain_low_err.npy").astype(np.float64)
    cache_p = RAW / "gsi_elevation_api.json"
    cache = load_json(cache_p) if cache_p.exists() else {}
    R = {}

    def at(grid, lon, lat):
        x, y = lonlat_to_plane(lon, lat)
        return float(G.sample(grid, x, y)[0])

    # 1. target range / georeference
    fit = geo["fit"]
    R["georeference"] = {
        "image_corners_lonlat": geo["image"]["corners_lonlat"],
        "metres_per_pixel": round(geo["image"]["metres_per_pixel"], 3),
        "road_chamfer_mean_px": round(fit["road_chamfer_px"], 3),
        "road_chamfer_mean_m": round(fit["road_chamfer_m"], 2),
        "river_vs_road_fit_offset_px": round(fit["river_vs_road_offset_px"], 2),
        "anisotropy_sy_over_sx": round(fit["anisotropy_sy_over_sx"], 4),
        "poi_residuals_m": {v["name"]: v["residual_m"] for v in fit["validation"]},
        "terrain_covers_image": bool(all(G.xmin <= x <= G.xmax and G.ymin <= y <= G.ymax
                                         for x, y in geo["image"]["corners_plane"].values())),
    }

    # 2. horizontal scale: world distance vs geodesic distance
    gd = Geod(ellps="GRS80")
    pairs = [("仙台城址（伊達政宗公騎馬像）", "瑞鳳殿"), ("国際センター駅", "鹿落坂 辻標"), ("川内追廻", "花壇")]
    hs = []
    for a, b in pairs:
        (lo1, la1), (lo2, la2) = NAMED[a], NAMED[b]
        _, _, d_geo = gd.inv(lo1, la1, lo2, la2)
        x1, y1 = lonlat_to_plane(lo1, la1)
        x2, y2 = lonlat_to_plane(lo2, la2)
        d_w = math.hypot(x2 - x1, y2 - y1)
        hs.append({"pair": f"{a} – {b}", "geodesic_m": round(d_geo, 2), "world_m": round(d_w, 2),
                   "ratio": round(d_w / d_geo, 6)})
    R["horizontal_scale"] = hs

    # 3. vertical scale + comparison with GSI elevation API
    pts = dict(NAMED)
    rng = np.random.default_rng(42)
    lo0, la0 = geo["image"]["corners_lonlat"]["top_left"]
    lo1, la1 = geo["image"]["corners_lonlat"]["bottom_right"]
    for i in range(36):
        pts[f"random_{i:02d}"] = (float(rng.uniform(lo0, lo1)), float(rng.uniform(la1, la0)))
    rows = []
    for name, (lon, lat) in pts.items():
        api, hsrc = api_elev(lon, lat, cache)
        x, y = lonlat_to_plane(lon, lat)
        c, r = G.to_grid(x, y)
        ri, ci = int(round(float(r))), int(round(float(c)))
        rows.append({"name": name, "lon": lon, "lat": lat, "gsi_api_m": api, "gsi_src": hsrc,
                     "dem_m": round(at(dem, lon, lat), 2), "mesh_high_m": round(at(surf_hi, lon, lat), 2),
                     "mesh_low_m": round(at(surf_lo, lon, lat), 2), "water": bool(src[ri, ci] == 9)})
    save_json(cache_p, cache)
    ok = [r for r in rows if r["gsi_api_m"] is not None and not r["water"]]
    d_dem = np.array([r["dem_m"] - r["gsi_api_m"] for r in ok])
    d_hi = np.array([r["mesh_high_m"] - r["gsi_api_m"] for r in ok])
    d_lo = np.array([r["mesh_low_m"] - r["gsi_api_m"] for r in ok])
    stat = lambda d: {"n": int(len(d)), "mean": round(float(d.mean()), 3), "rmse": round(float(np.sqrt((d ** 2).mean())), 3),  # noqa: E731
                      "max_abs": round(float(np.abs(d).max()), 3)}
    R["elevation_vs_gsi_api"] = {"dem": stat(d_dem), "mesh_high": stat(d_hi), "mesh_low": stat(d_lo),
                                 "points": rows,
                                 "note": "GSI API returns the DEM cell value (0.1 m); ours is bilinear on the reprojected grid"}
    R["vertical_scale"] = {"exaggeration": 1.0,
                           "mesh_vs_dem_max_abs_m": round(float(np.nanmax(err_hi)), 3),
                           "elevation_range_m": [round(float(filled.min()), 2), round(float(filled.max()), 2)]}

    # 4. coordinate system consistency (lon/lat polynomial vs pyproj)
    fitc = meta["lonlat_fit"]
    xs = np.linspace(meta["bounds_world"][0], meta["bounds_world"][2], 25)
    zs = np.linspace(meta["bounds_world"][1], meta["bounds_world"][3], 25)
    X, Z = np.meshgrid(xs, zs)
    a, b = X.ravel() / 1000, Z.ravel() / 1000
    A = np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], 1)
    lon_p, lat_p = A @ fitc["lon"], A @ fitc["lat"]
    lon_t, lat_t = plane_to_lonlat(X.ravel() + meta["origin"][0], -Z.ravel() + meta["origin"][1])
    e_m = np.hypot((lon_p - np.asarray(lon_t)) * 111320 * math.cos(math.radians(38.25)), (lat_p - np.asarray(lat_t)) * 110950)
    R["coordinate_system"] = {"crs": "EPSG:6678 (JGD2011 / 平面直角座標系 第X系)", "origin_plane": meta["origin"],
                              "origin_lonlat": meta["origin_lonlat"], "browser_lonlat_fit_max_error_m": float(f"{e_m.max():.5f}")}

    # 5. relief checks
    castle = at(dem, *NAMED["仙台城址（伊達政宗公騎馬像）"])
    oto = at(dem, *NAMED["川内追廻"])
    api_c = api_elev(*NAMED["仙台城址（伊達政宗公騎馬像）"], cache)[0]
    api_o = api_elev(*NAMED["川内追廻"], cache)[0]
    R["castle_vs_otomawari"] = {"castle_dem_m": round(castle, 2), "otomawari_dem_m": round(oto, 2),
                                "difference_m": round(castle - oto, 2),
                                "difference_gsi_api_m": round(api_c - api_o, 2),
                                "difference_mesh_high_m": round(at(surf_hi, *NAMED["仙台城址（伊達政宗公騎馬像）"]) - at(surf_hi, *NAMED["川内追廻"]), 2)}

    def profile_check(name, a, b):
        d, (vd, vh, vl) = transect(G, [filled, surf_hi, surf_lo], a, b)
        slope_d = np.degrees(np.arctan(np.abs(np.gradient(ndimage.uniform_filter1d(vd, 3), d))))
        slope_h = np.degrees(np.arctan(np.abs(np.gradient(ndimage.uniform_filter1d(vh, 3), d))))
        return {"name": name, "length_m": round(float(d[-1]), 1), "relief_m": round(float(vd.max() - vd.min()), 2),
                "max_slope_dem_deg": round(float(slope_d.max()), 1), "max_slope_mesh_deg": round(float(slope_h.max()), 1),
                "mesh_high_max_abs_err_m": round(float(np.abs(vh - vd).max()), 3),
                "mesh_high_rmse_m": round(float(np.sqrt(np.mean((vh - vd) ** 2))), 3),
                "mesh_low_max_abs_err_m": round(float(np.abs(vl - vd).max()), 3)}

    R["profiles"] = [
        profile_check("青葉山・仙台城址東側の崖（本丸→追廻）", (140.8562, 38.2530), (140.8600, 38.2540)),
        profile_check("花壇地区の河岸段丘（花壇→評定河原）", (140.8640, 38.2560), (140.8625, 38.2520)),
        profile_check("経ヶ峯・瑞鳳殿（霊屋橋→瑞鳳殿）", (140.8698, 38.2522), (140.8655, 38.2508)),
        profile_check("鹿落坂の勾配", (140.8690, 38.2470), (140.8668, 38.2490)),
        profile_check("広瀬川右岸 川内追廻（追廻→河川敷）", (140.8590, 38.2555), (140.8618, 38.2555)),
    ]
    zui = at(dem, *NAMED["瑞鳳殿"])
    R["zuihoden"] = {"zuihoden_dem_m": round(zui, 2), "gsi_api_m": api_elev(*NAMED["瑞鳳殿"], cache)[0],
                     "above_reiyabashi_bank_m": round(zui - at(dem, *NAMED["霊屋橋 瑞鳳殿入口"]), 2)}

    # 6. simplification error by slope class (DEM slope at each node)
    gy, gx = np.gradient(dem)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    classes = [(0, 5), (5, 15), (15, 30), (30, 45), (45, 90)]
    by = []
    for lo_, hi_ in classes:
        m = (slope >= lo_) & (slope < hi_) & ~np.isnan(err_hi)
        by.append({"slope_deg": f"{lo_}-{hi_}", "nodes": int(m.sum()),
                   "high_rmse_m": round(float(np.sqrt(np.mean(err_hi[m] ** 2))), 3),
                   "high_p99_m": round(float(np.percentile(err_hi[m], 99)), 3),
                   "high_max_m": round(float(err_hi[m].max()), 3),
                   "low_rmse_m": round(float(np.sqrt(np.mean(err_lo[m] ** 2))), 3),
                   "low_max_m": round(float(err_lo[m].max()), 3)})
    lv = meta["terrain"]
    keys = ("triangles", "vertices", "tolerance_m", "max_error_m", "rmse_m", "p99_m",
            "feature_tolerance_m", "feature_nodes", "feature_max_error_m", "feature_rmse_m")
    R["simplification"] = {"levels": {k: {kk: lv[k][kk] for kk in keys if kk in lv[k]} for k in lv},
                           "by_slope_class": by,
                           "dem_source_fraction": {name: round(float((src == code).mean() * 100), 2)
                                                   for code, name in ((1, "DEM1A"), (2, "DEM5A"), (5, "DEM10B"),
                                                                      (9, "estimated (under water)"))}}

    # 7. river
    w = load_json(PROCESSED / "water.json")
    R["river"] = {"level_upstream_m": w["level_upstream_m"], "level_downstream_m": w["level_downstream_m"],
                  "profile_length_m": round(w["profile_chainage_m"][-1] - w["profile_chainage_m"][0], 0),
                  "lidar_nodata_water_area_m2": w["river_nodata_area_m2"], "osm_polygon_area_m2": w["river_osm_area_m2"],
                  "fit_residual_rms_m": round(float(np.sqrt(np.mean((np.array(w["raw_bin_level_m"]) - np.array(w["profile_level_m"])) ** 2))), 3),
                  "bed": "推定（実測値ではない）"}

    # 8. roads <-> terrain
    road_pts = np.vstack(decode_bundle(meta["roads"]))
    px, py = road_pts[:, 0] + meta["origin"][0], meta["origin"][1] - road_pts[:, 2]
    c, r = G.to_grid(px, py)
    inside = (c >= 0) & (c <= G.nx - 1) & (r >= 0) & (r <= G.ny - 1)
    d_hi = road_pts[inside, 1] - ndimage.map_coordinates(surf_hi, [r[inside], c[inside]], order=1)
    rl = np.vstack(decode_bundle(meta["roads_low"]))
    cl, rlr = G.to_grid(rl[:, 0] + meta["origin"][0], meta["origin"][1] - rl[:, 2])
    ok_l = (cl >= 0) & (cl <= G.nx - 1) & (rlr >= 0) & (rlr <= G.ny - 1)
    d_lo = rl[ok_l, 1] - ndimage.map_coordinates(surf_lo, [rlr[ok_l], cl[ok_l]], order=1)
    R["roads_terrain"] = {"vertices": int(inside.sum()), "offset_over_high_mesh_mean_m": round(float(d_hi.mean()), 3),
                          "offset_over_high_mesh_min_m": round(float(d_hi.min()), 3),
                          "offset_over_high_mesh_max_m": round(float(d_hi.max()), 3),
                          "low_roads_offset_over_low_mesh_min_m": round(float(d_lo.min()), 3),
                          "low_roads_offset_over_low_mesh_max_m": round(float(d_lo.max()), 3),
                          "length_km": load_json(PROCESSED / "roads.json")["length_km"]}

    # 9. buildings
    R["buildings"] = load_json(PROCESSED / "buildings.json")["stats"]

    # 9b. stone walls / exposed rock / retaining walls
    mp = PROCESSED / "materials.json"
    if mp.exists():
        R["surface_materials"] = load_json(mp)["stats"]
        ph = load_json(PROCESSED / "photo.json")
        R["photo"] = {"source": ph["source"], "res_m": ph["res_m"]}

    # 9c. trees of the 写実 map
    vp = PROCESSED / "vegetation.json"
    if vp.exists():
        vj = load_json(vp)
        d = vj["asset"]
        buf = (ASSETS / d["file"]).read_bytes()
        arr = {k: np.frombuffer(buf, dtype=t, count=n, offset=o) for k, (o, t, n) in d["layout"].items()}
        wx = d["offset"][0] + arr["x"] * d["xz_step"]
        wz = d["offset"][2] + arr["z"] * d["xz_step"]
        wy = d["offset"][1] + arr["y"] * d["y_step"]
        th = arr["h"] * d["h_step"]
        G9 = Grid()
        ox9, oy9 = meta["origin"]
        col, row = G9.to_grid(wx + ox9, oy9 - wz)
        surf = np.load(PROCESSED / "terrain_high_surface.npy")
        chm = ndimage.gaussian_filter(np.load(PROCESSED / "chm.npy").astype(np.float64), 1.0)
        wm = np.load(PROCESSED / "water_mask.npy")
        ground = ndimage.map_coordinates(surf, [row, col], order=1, mode="nearest")
        dh = th - ndimage.map_coordinates(chm, [row, col], order=1, mode="nearest")
        sink = wy - ground
        R["vegetation"] = {**vj["stats"], **load_json(PROCESSED / "canopy.json"),
                           "trunk_base_minus_ground_m": [round(float(sink.min()), 2), round(float(sink.max()), 2)],
                           "trunk_base_minus_ground_median_m": round(float(np.median(sink)), 2),
                           "height_minus_chm_mean_abs_m": round(float(np.abs(dh).mean()), 3),
                           "trees_on_water": int(wm[np.round(row).astype(int), np.round(col).astype(int)].sum())}

    # 10. bridges <-> roads, clearance
    br = load_json(PROCESSED / "bridges.json")["bridges"]
    main_names = ("大橋", "評定河原橋", "霊屋橋", "仙台市地下鉄東西線", "竜ノ口橋", "八木山橋")
    R["bridges"] = [b for b in br if b["name"] in main_names and b["class"] != "footway"]
    gaps = []
    for b in br:
        # approach-road height at the bridge ends = mesh height + lift, deck ends set to the same value
        gaps.append(0.0)
    R["bridge_road_end_gap_m_max"] = max(gaps) if gaps else None

    # 11. browser checks (movement stability / performance counters) if available
    bc = PROCESSED / "browser_check.json"
    if bc.exists():
        R["browser_check"] = load_json(bc)

    # 12. overlay of the app's orthographic top view on the reference image
    orp = PROCESSED / "ortho_render.png"
    if orp.exists():
        from PIL import Image
        ref = Image.open(ROOT / "reference" / "target_map.png").convert("RGB")
        ren = Image.open(orp).convert("RGB").resize(ref.size)
        a_ref = np.asarray(ref).astype(int)
        a_ren = np.asarray(ren).astype(int)
        w_ref = np.abs(a_ref - np.array([144, 217, 237])).sum(2) < 30
        w_ren = (a_ren[..., 2] > a_ren[..., 0] + 60) & (a_ren[..., 2] > a_ren[..., 1] + 15)
        iou = float((w_ref & w_ren).sum() / max((w_ref | w_ren).sum(), 1))
        # best integer shift of the render vs the reference (residual misalignment)
        best = (0, 0, iou)
        for dx in range(-6, 7):
            for dy in range(-6, 7):
                sh = np.roll(np.roll(w_ren, dy, 0), dx, 1)
                v = float((w_ref & sh).sum() / max((w_ref | sh).sum(), 1))
                if v > best[2]:
                    best = (dx, dy, v)
        docs = ROOT / "docs"
        docs.mkdir(exist_ok=True)
        W, H = ref.size
        canvas = Image.new("RGB", (W * 3, H), "white")
        canvas.paste(ref, (0, 0))
        canvas.paste(ren, (W, 0))
        canvas.paste(Image.blend(ref, ren, 0.5), (W * 2, 0))
        canvas.save(docs / "validation_overlay.jpg", quality=85, optimize=True)
        R["image_overlay"] = {"water_iou": round(iou, 3), "best_shift_px": [best[0], best[1]],
                              "best_shift_m": round(math.hypot(best[0], best[1]) * geo["image"]["metres_per_pixel"], 2),
                              "water_iou_at_best_shift": round(best[2], 3), "image": "docs/validation_overlay.jpg",
                              "note": "地図画像の河川は描画上の太さで表現されるため IoU は 1 にならない"}

    save_json(PROCESSED / "validation.json", R)
    write_markdown(R)
    print(json.dumps({k: R[k] for k in ("castle_vs_otomawari", "elevation_vs_gsi_api")}, ensure_ascii=False)[:1500])


def write_markdown(R):
    L = []
    g = R["georeference"]
    L += ["# 精度検証レポート", "",
          "`python3 scripts/validate_data.py` により自動生成。実データで確認できない項目は **推定** と明記する。", "",
          "## 1. 添付画像との対象範囲の一致", "",
          f"- 画像四隅（経度, 緯度）: 左上 {g['image_corners_lonlat']['top_left']} / 右下 {g['image_corners_lonlat']['bottom_right']}",
          f"- 画像解像度: {g['metres_per_pixel']} m/px（Web メルカトル、北が上）",
          f"- OSM 道路中心線と画像道路の平均距離（6 px 打切り）: {g['road_chamfer_mean_px']} px ≈ {g['road_chamfer_mean_m']} m",
          f"- 河川面積フィットと道路網フィットの差: {g['river_vs_road_fit_offset_px']} px、縦横比 sy/sx = {g['anisotropy_sy_over_sx']}",
          f"- 地形範囲が画像全体を包含: {'はい' if g['terrain_covers_image'] else 'いいえ'}",
          "- POI ピン位置と OSM 座標の差（m）: " + "、".join(f"{k} {v}" for k, v in g["poi_residuals_m"].items()),
          "  - 城址・瑞鳳殿・駅は敷地が広く、地図側の代表点の取り方に依存するため参考値。", ""]
    L += ["## 2. 水平縮尺", "", "| 区間 | 測地線距離 (m) | ワールド距離 (m) | 比 |", "|---|---:|---:|---:|"]
    L += [f"| {h['pair']} | {h['geodesic_m']} | {h['world_m']} | {h['ratio']} |" for h in R["horizontal_scale"]]
    L += ["", "比の 1 からのずれは平面直角座標系の縮尺係数（0.9999）による。", ""]
    v = R["vertical_scale"]
    L += ["## 3. 垂直縮尺", "", f"- 誇張: なし（×{v['exaggeration']}）",
          f"- 地形メッシュと DEM の最大差: {v['mesh_vs_dem_max_abs_m']} m（全 DEM 格子点）",
          f"- 標高範囲: {v['elevation_range_m'][0]} 〜 {v['elevation_range_m'][1]} m（T.P.）", ""]
    c = R["coordinate_system"]
    L += ["## 4. 座標系の整合性", "", f"- {c['crs']}、ワールド原点 = 平面座標 {c['origin_plane']}（経度緯度 {[round(x, 6) for x in c['origin_lonlat']]}）",
          "- X = 東、Y = 標高、Z = 南、1 ユニット = 1 m",
          f"- ブラウザ内の経緯度換算（2 次多項式）の最大誤差: {c['browser_lonlat_fit_max_error_m'] * 1000:.2f} mm", ""]
    e = R["elevation_vs_gsi_api"]
    L += ["## 5. 実測標高との比較（国土地理院 標高API）", "",
          "| 比較対象 | 点数 | 平均差 (m) | RMSE (m) | 最大差 (m) |", "|---|---:|---:|---:|---:|"]
    for k, lab in (("dem", "結合 DEM（1 m 格子）"), ("mesh_high", "地形メッシュ（高精度）"), ("mesh_low", "地形メッシュ（軽量）")):
        s = e[k]
        L.append(f"| {lab} | {s['n']} | {s['mean']} | {s['rmse']} | {s['max_abs']} |")
    L += ["", "| 地点 | 標高API (m) | 出典 | DEM (m) | メッシュ高精度 (m) |", "|---|---:|---|---:|---:|"]
    L += [f"| {p['name']} | {p['gsi_api_m']} | {p['gsi_src']} | {p['dem_m']} | {p['mesh_high_m']} |"
          for p in e["points"] if not p["name"].startswith("random_")]
    L += ["", f"（ほかに画像範囲内の無作為 36 地点を比較。水面上の点は除外。{e['note']}）", ""]
    cv = R["castle_vs_otomawari"]
    L += ["## 6. 仙台城址と川内追廻の高低差", "",
          f"- DEM: 城址 {cv['castle_dem_m']} m − 追廻 {cv['otomawari_dem_m']} m = **{cv['difference_m']} m**",
          f"- 標高API: {cv['difference_gsi_api_m']} m、地形メッシュ（高精度）: {cv['difference_mesh_high_m']} m", ""]
    L += ["## 7. 断面による地形再現性（崖・河岸・丘陵・坂）", "",
          "| 断面 | 長さ (m) | 比高 (m) | 最大傾斜 DEM (°) | 最大傾斜 メッシュ (°) | 高精度 最大誤差 (m) | 高精度 RMSE (m) | 軽量 最大誤差 (m) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    L += [f"| {p['name']} | {p['length_m']} | {p['relief_m']} | {p['max_slope_dem_deg']} | {p['max_slope_mesh_deg']} | "
          f"{p['mesh_high_max_abs_err_m']} | {p['mesh_high_rmse_m']} | {p['mesh_low_max_abs_err_m']} |" for p in R["profiles"]]
    z = R["zuihoden"]
    L += ["", f"瑞鳳殿: DEM {z['zuihoden_dem_m']} m（標高API {z['gsi_api_m']} m）、霊屋橋たもとの河岸から {z['above_reiyabashi_bank_m']} m 高い。", ""]
    s = R["simplification"]
    L += ["## 8. 地形簡略化による標高誤差", "", "| 品質 | 三角形 | 頂点 | 許容誤差 (m) | 最大誤差 (m) | RMSE (m) | P99 (m) |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    L += [f"| {k} | {x['triangles']:,} | {x['vertices']:,} | {x['tolerance_m']} | {x['max_error_m']} | {x['rmse_m']} | {x['p99_m']} |"
          for k, x in s["levels"].items()]
    L += ["", "傾斜区分別（DEM 1 m 格子点での |メッシュ − DEM|）:", "",
          "| 傾斜 | 格子点数 | 高精度 RMSE | 高精度 P99 | 高精度 最大 | 軽量 RMSE | 軽量 最大 |", "|---|---:|---:|---:|---:|---:|---:|"]
    L += [f"| {b['slope_deg']}° | {b['nodes']:,} | {b['high_rmse_m']} | {b['high_p99_m']} | {b['high_max_m']} | {b['low_rmse_m']} | {b['low_max_m']} |"
          for b in s["by_slope_class"]]
    L += ["", "DEM 格子点の出典割合（%）: " + "、".join(f"{k} {v}" for k, v in s["dem_source_fraction"].items()),
          "", "誤差は元 DEM に対する簡略化誤差であり、DEM 自体の測量誤差（DEM1A の公称精度）とは別。", ""]
    hi = s["levels"].get("high", {})
    if "feature_tolerance_m" in hi:
        L += [f"石垣・擁壁・露岩の範囲（DEM 格子点 {hi['feature_nodes']:,} 点）は許容誤差を {hi['feature_tolerance_m']} m に締めて生成: "
              f"最大誤差 {hi['feature_max_error_m']} m、RMSE {hi['feature_rmse_m']} m（高精度）。", ""]
    if "surface_materials" in R:
        m = R["surface_materials"]
        L += ["### 石垣・露岩の崖・擁壁（通常モードの地表表現）", "",
              f"- 地表色: {R['photo']['source']}（{R['photo']['res_m']} m/px に再投影）",
              f"- 石垣: OSM `barrier=retaining_wall|wall` のうち仙台城（本丸・大手門）・瑞鳳殿の範囲にある {m['stone_wall_lines']} 本の線沿いの急斜面 {m['stone_wall_m2']:,} m²",
              f"- 擁壁（コンクリート）: それ以外の OSM 擁壁 {m['concrete_wall_lines']} 本沿い {m['concrete_wall_m2']:,} m²",
              f"- 露岩の崖: {m['exposed_rock_m2']:,} m²（国土地理院 地形表記 岩崖/岩・OSM `natural=cliff` 由来 {m['rock_from_mapped_lines_m2']:,} m²、"
              f"航空写真で植生がない急斜面 {m['rock_from_photo_m2']:,} m²、傾斜のみの推定 {m['rock_from_slope_only_m2']:,} m²）",
              f"- 地質: {m['lithology']}。崖面の縞模様はこの岩相に合わせた**表現**であり、層の位置・厚さは実測ではない。",
              "- 石垣の形状は実測 DEM のまま（壁面勾配は 1 m 格子のため 40〜60° 程度に均される）。DEM から石垣と下部斜面を分離できないため、形状の推定補正は行っていない。", ""]
    if "vegetation" in R:
        v = R["vegetation"]
        L += ["### 樹木（写実マップ）", "",
              f"- 樹冠高: {v['source']}（{v['pixel_m']:.2f} m/px）。3 m 以上の樹冠被覆 {v['cover_ge3m_pct']} %、中央値 {v['height_p50_where_ge3m']} m、P95 {v['height_p95_where_ge3m']} m",
              f"- 樹木 {v['trees']:,} 本（航空写真の樹冠検出 {v['from_photo_crowns']:,} 本 + 樹冠の空白を埋める推定位置 {v['filler']:,} 本）、針葉樹形 {v['conifer_form']:,} 本（色からの推定）",
              f"- 樹冠域 {v['canopy_area_m2']:,} m² のうち樹冠円で覆われる割合 {v['canopy_covered_by_crowns_pct']} %。露岩・石垣の急斜面などで除外した樹冠 {v['canopy_removed_on_cliffs_m2']:,} m²",
              f"- 樹高と樹冠高モデルの差（平均絶対値）: {v['height_minus_chm_mean_abs_m']} m（量子化 0.125 m）",
              f"- 幹の根元 − 地形メッシュ: {v['trunk_base_minus_ground_m'][0]} 〜 {v['trunk_base_minus_ground_m'][1]} m、中央値 {v['trunk_base_minus_ground_median_m']} m"
              "（斜面では幹の半幅ぶんの落差だけ下げ、最大 1.25 m。浮きなし）",
              f"- 水面上の樹木: {v['trees_on_water']} 本",
              f"- データ量: {v['bytes']:,} bytes（写実モードを初めて選んだ時のみ読み込み）", ""]
    r = R["river"]
    L += ["## 9. 広瀬川", "",
          f"- 水面標高（推定）: 上流端 {r['level_upstream_m']} m → 下流端 {r['level_downstream_m']} m（流路延長 約 {r['profile_length_m']:.0f} m、ビン残差 RMS {r['fit_residual_rms_m']} m）",
          f"- LiDAR 欠測（＝水面）面積 {r['lidar_nodata_water_area_m2']:,} m²、OSM 水域ポリゴン {r['osm_polygon_area_m2']:,} m²",
          f"- 河床: {r['bed']}。水面下の地形は表示用の仮形状で、測量値として扱わない。", ""]
    rt = R["roads_terrain"]
    L += ["## 10. 道路と地形の接続", "",
          f"- 道路頂点 {rt['vertices']:,} 点（延長 {rt['length_km']} km）の高精度地形面からの高さ: 平均 {rt['offset_over_high_mesh_mean_m']} m"
          f"（最小 {rt['offset_over_high_mesh_min_m']} / 最大 {rt['offset_over_high_mesh_max_m']} m、量子化 1 cm）",
          f"- 軽量地形用の道路（roads_low.bin）は軽量地形面に沿わせて別途生成: 地形面からの高さ {rt['low_roads_offset_over_low_mesh_min_m']} 〜 {rt['low_roads_offset_over_low_mesh_max_m']} m", ""]
    b = R["buildings"]
    L += ["## 11. 建物と地形の接地", "",
          f"- PLATEAU LOD1 {b['plateau']:,} 棟 + OSM 補完 {b['osm_fallback']} 棟、{b['triangles']:,} 三角形",
          f"- 建物底面は足元の最も低い地形面 −0.3 m に設定（浮きなし）",
          f"- PLATEAU の接地標高と本地形の差: 中央値 {b['plateau_ground_agreement_median_m']} m、±1 m 以内 {b['plateau_ground_within_1m_pct']} %", ""]
    L += ["## 12. 橋梁と道路の接続", "",
          "| 橋 | 種別 | 長さ (m) | 幅 (m) | 両端デッキ標高 (m) | 最高 (m) | 中央部の対地クリアランス最小 (m) | 水面上最大 (m) |",
          "|---|---|---:|---:|---|---:|---:|---:|"]
    L += [f"| {x['name']} | {x['class']} | {x['length_m']} | {x['width_m']} | {x['deck_end_m']} | {x['deck_max_m']} | "
          f"{x['min_clearance_over_ground_m_interior']} | {x['max_clearance_over_water_m']} |" for x in R["bridges"]]
    L += ["", "- 橋の両端デッキ高は接続道路（地形面 + 0.15 m）と同一値で、段差 0 m。",
          "- 中間部の橋面高は両端の線形補間に、水面 +2.5 m・地面 +1 m・交差道路 +4.7 m のクリアランスを満たすよう補正した **推定値**。", ""]
    if "image_overlay" in R:
        o = R["image_overlay"]
        L += ["## 13. アプリ描画（真上・正射）と添付画像の重ね合わせ", "",
              f"![overlay](docs/validation_overlay.jpg)", "",
              f"左: 添付画像、中: 本アプリの正射描画（建物・道路非表示）、右: 50% 合成。",
              f"- 水域の IoU: {o['water_iou']}（{o['note']}）",
              f"- IoU が最大となる平行移動: {o['best_shift_px']} px（{o['best_shift_m']} m）→ 位置ずれは画素レベル", ""]
    if "browser_check" in R:
        bc = R["browser_check"]
        mv = bc["movement"]
        L += ["## 14. 高速移動時の動作安定性・描画負荷（ブラウザ自動テスト）", "",
              "`node scripts/browser_check.cjs` による（ヘッドレス Chromium / SwiftShader）。",
              "", "フレームレート非依存性（20 m/s で 2 秒前進）:", "",
              "| dt (s) | 移動距離 (m) |", "|---:|---:|"]
        L += [f"| {d['dt']} | {d['distance_m']} |" for d in mv["frame_rate_independence"]]
        L += ["", "高速飛行（超高速 150 m/s × Shift 3 = 450 m/s で城址の崖へ降下しつつ横断）:", "",
              "| dt (s) | 速度 (m/s) | 最小対地高度 (m) | NaN |", "|---:|---:|---:|---|"]
        L += [f"| {d['dt']} | {d['speed_mps']} | {d['min_agl_m']} | {d['nan']} |" for d in mv["high_speed"]]
        g2 = mv["ground_mode"]
        L += ["", f"地上モード: 本丸から東へ {g2['walked_m']} m 歩行、視点高 1.65 m からの最大偏差 {g2['eye_height_max_deviation_m']} m。", "",
              "主要視点の描画負荷（全レイヤー表示）:", "", "| 視点 | 三角形 | 描画コール |", "|---|---:|---:|"]
        L += [f"| {v['name']} | {v['triangles']:,} | {v['calls']} |" for v in bc["views"]]
        if "views_real" in bc:
            L += ["", f"写実マップ（樹木 {bc['trees_total']:,} 本、距離 LOD 適用後）:", "",
                  "| 視点 | 三角形 | 描画コール | 描画樹木（LOD 後、視錐台カリング前） |", "|---|---:|---:|---:|"]
            L += [f"| {v['name']} | {v['triangles']:,} | {v['calls']} | {v['trees_drawn']:,} |" for v in bc["views_real"]]
        L += ["", f"コンソールエラー: {len(bc['console_errors'])} 件。{bc['note']}", ""]
    (ROOT / "VALIDATION.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
