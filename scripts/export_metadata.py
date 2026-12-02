"""Assemble public/assets/metadata.json from the outputs of the other steps."""
from __future__ import annotations

import math

import numpy as np

from common import ASSETS, PROCESSED, load_georef, load_json, lonlat_to_plane, plane_to_lonlat, save_json
from geo_grid import Grid

# Teleport targets: OSM coordinates of each place, camera azimuth (direction the
# camera is placed FROM, degrees clockwise from north), distance and elevation angle.
PLACES = [
    # id, name, lon, lat, from_azimuth, distance, elevation_deg, source
    ("castle", "仙台城址", 140.8567851, 38.2532756, 80, 420, 22, "OSM node 746759343 伊達政宗公騎馬像"),
    ("otomawari", "川内追廻", 140.8599776, 38.2552215, 60, 380, 28, "OSM node 8392490441 川内追廻"),
    ("kadan", "花壇", 140.8633089, 38.2539641, 330, 380, 30, "OSM node 8392490443 花壇"),
    ("kokusai", "国際センター", 140.8573, 38.2587, 110, 330, 25, "OSM way 104965724 / 345688594 仙台国際センター"),
    ("nishikoen", "西公園", 140.861653, 38.261417, 200, 380, 28, "OSM relation 16202585 西公園"),
    ("zuihoden", "瑞鳳殿", 140.8661876, 38.2507946, 315, 330, 26, "OSM node 9976575471 瑞鳳殿"),
    ("ohashi", "大橋", 140.860085, 38.258168, 160, 220, 18, "OSM way 38812565 大橋"),
    ("shishiochi", "鹿落坂", 140.8677716, 38.2482978, 250, 260, 24, "OSM node 8608849127 越路 鹿落坂 辻標"),
]


def fit_poly(a, b, v):
    A = np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], 1)
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    return c, A


def main():
    geo = load_georef()
    G = Grid()
    ox, oy = geo["plane"]["origin"]
    H = np.load(PROCESSED / "dem_filled.npy")
    hm = load_json(PROCESSED / "heightmap.json")

    def ground(x, z):  # world -> DEM elevation
        return float(G.sample(H, x + ox, oy - z)[0])

    # --- lon/lat <-> world polynomial fits (pyproj is the reference)
    xs = np.linspace(G.xmin - 700, G.xmax + 700, 41)
    ys = np.linspace(G.ymin - 700, G.ymax + 700, 41)
    X, Y = np.meshgrid(xs, ys)
    lon, lat = plane_to_lonlat(X.ravel(), Y.ravel())
    lon, lat = np.asarray(lon), np.asarray(lat)
    wx, wz = X.ravel() - ox, -(Y.ravel() - oy)
    cl, A = fit_poly(wx / 1000, wz / 1000, lon)
    ca, _ = fit_poly(wx / 1000, wz / 1000, lat)
    ref = [round(float(lon.mean()), 4), round(float(lat.mean()), 4)]
    cx, B = fit_poly((lon - ref[0]) * 100, (lat - ref[1]) * 100, wx)
    cz, _ = fit_poly((lon - ref[0]) * 100, (lat - ref[1]) * 100, wz)
    e_ll = max(np.abs(A @ cl - lon).max() * 111000 * math.cos(math.radians(38.25)), np.abs(A @ ca - lat).max() * 111000)
    e_w = max(np.abs(B @ cx - wx).max(), np.abs(B @ cz - wz).max())
    print(f"lon/lat fit max error ~{e_ll * 1000:.2f} mm, inverse {e_w * 1000:.2f} mm")

    # --- places
    places = []
    for pid, name, lo, la, az, dist, el, src in PLACES:
        px, py = lonlat_to_plane(lo, la)
        tx, tz = px - ox, -(py - oy)
        ty = ground(tx, tz)
        a = math.radians(az)
        cx_ = tx + math.sin(a) * dist * math.cos(math.radians(el))
        cz_ = tz - math.cos(a) * dist * math.cos(math.radians(el))
        cy_ = ty + dist * math.sin(math.radians(el))
        cy_ = max(cy_, ground(cx_, cz_) + 20)
        dx, dy, dz = tx - cx_, ty - cy_, tz - cz_
        yaw = math.atan2(-dx, -dz)
        pitch = math.atan2(dy, math.hypot(dx, dz))
        places.append({"id": pid, "name": name, "pos": [round(cx_, 1), round(cy_, 1), round(cz_, 1)],
                       "yaw": round(yaw, 4), "pitch": round(pitch, 4),
                       "target": [round(tx, 1), round(ty, 1), round(tz, 1)], "target_lonlat": [lo, la], "source": src})
    # overview: from the south, high, whole map in view
    xmin_w, zmax_w = G.xmin - ox, -(G.ymin - oy)
    zmin_w = -(G.ymax - oy)
    ov = {"id": "overview", "name": "全体俯瞰", "pos": [0.0, 1000.0, round(zmax_w + 520, 1)]}
    tgt = (0.0, 40.0, (zmin_w + zmax_w) / 2 - 80)
    dx, dy, dz = tgt[0] - ov["pos"][0], tgt[1] - ov["pos"][1], tgt[2] - ov["pos"][2]
    ov["yaw"] = round(math.atan2(-dx, -dz), 4)
    ov["pitch"] = round(math.atan2(dy, math.hypot(dx, dz)), 4)
    ov["target"] = list(tgt)
    places.append(ov)
    # start: oblique view from the south-east over the meander towards the castle
    start = {"id": "start", "name": "初期位置", "pos": [520.0, 330.0, 760.0]}
    tg = (-150.0, 60.0, -40.0)
    dx, dy, dz = tg[0] - start["pos"][0], tg[1] - start["pos"][1], tg[2] - start["pos"][2]
    start["yaw"] = round(math.atan2(-dx, -dz), 4)
    start["pitch"] = round(math.atan2(dy, math.hypot(dx, dz)), 4)

    frame = [[round(c[0] - ox, 2), round(-(c[1] - oy), 2)] for c in geo["image"]["corners_plane"].values()]
    terrain = load_json(PROCESSED / "terrain_levels.json")
    meta = {
        "version": 1,
        "crs": "EPSG:6678 (JGD2011 / Japan Plane Rectangular CS X)",
        "axes": "X = east, Y = elevation (T.P.), Z = south; 1 unit = 1 m; horizontal & vertical scale 1:1",
        "origin": [ox, oy],
        "origin_lonlat": geo["plane"]["origin_lonlat"],
        "bounds_world": [G.xmin - ox, -(G.ymax - oy), G.xmax - ox, -(G.ymin - oy)],
        "image_frame_world": frame,
        "image_corners_lonlat": geo["image"]["corners_lonlat"],
        "elevation": {"min": round(float(H.min()), 2), "max": round(float(H.max()), 2)},
        "lonlat_fit": {"lon": cl.tolist(), "lat": ca.tolist(), "inv_x": cx.tolist(), "inv_z": cz.tolist(),
                       "ref_lonlat": ref},
        "heightmap": hm,
        "terrain": {k: terrain[k] for k in ("high", "low") if k in terrain},
        "places": places,
        "start": start,
    }
    for key, fname in (("water", "water.json"), ("roads", "roads.json"), ("roads_low", "roads_low.json"), ("bridges", "bridges.json"),
                       ("buildings", "buildings.json"), ("landcover", "landcover.json"), ("minimap", "minimap.json"),
                       ("photo", "photo.json"), ("materials", "materials.json"), ("vegetation", "vegetation.json")):
        p = PROCESSED / fname
        if p.exists():
            j = load_json(p)
            meta[key] = j.get("asset", j)
    save_json(ASSETS / "metadata.json", meta, indent=None)
    print(f"wrote {ASSETS / 'metadata.json'}")


if __name__ == "__main__":
    main()
