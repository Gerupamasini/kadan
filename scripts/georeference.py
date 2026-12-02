"""Georeference the target map image (reference/target_map.png).

Method
------
The screenshot is a north-up Web-Mercator web map. Its pixel -> geographic
relation is therefore fully described by three parameters: the Web-Mercator
world-pixel position of the image's top-left corner (X0, Y0) at a reference
zoom, and a uniform scale s (world px per image px).

1. Initial estimate: least squares on two subway-station icons whose OSM
   positions are known (国際センター駅, 大町西公園駅).
2. Refinement: the Hirose-river water area is extracted from the image by
   colour and compared with OSM water polygons rasterised with the candidate
   transform. (X0, Y0, s) are optimised to maximise IoU. This uses thousands of
   river-bank pixels instead of a few hand-picked points.
3. Validation: residuals of independent POI icons (museum, castle, Zuihoden,
   Sendai Daijingu) vs. their OSM coordinates are reported in metres, together
   with an anisotropic (sx != sy) fit as a check that the image is not
   stretched.

Output: data/processed/georef.json (image corners, centre, study bounds in
EPSG:6678, validation statistics) and data/processed/georef_overlay.png.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, optimize

from common import (PROCESSED, RAW, REFERENCE_IMAGE, load_json, lonlat_to_plane,
                    lonlat_to_world_px, plane_to_lonlat, save_json, world_px_to_lonlat)

ZREF = 16.0
WATER_RGB = np.array([144, 217, 237])

# icon centres measured in the image (pixel centre of the marker symbol)
# and the corresponding OSM object (node id or way id -> centroid)
STATION_ICONS = {
    "国際センター駅": ((197.0, 75.0), ("node", 3594254135)),
    "大町西公園駅": ((499.0, 140.0), ("node", 3651059967)),
}
# POI markers are pins: circle centre measured in the image, anchor = pin tip
# 21.5 px below the centre (measured on the museum/castle/Zuihoden pins).
PIN_TIP = 21.5
VALIDATION_ICONS = {
    "仙台市博物館": ((188.5, 277.5 + PIN_TIP), ("name", "仙台市博物館")),
    "仙台城跡(青葉城址)": ((194.5, 443.5 + PIN_TIP), ("way", 60100947)),
    "瑞鳳殿": ((622.5, 586.5 + PIN_TIP), ("node", 9976575471)),
    "仙臺大神宮": ((575.5, 166.5 + PIN_TIP), ("node", 12951769598)),
}


def osm_index(osm):
    nodes, ways, byname = {}, {}, {}
    for e in osm["elements"]:
        if e["type"] == "node":
            nodes[e["id"]] = (e["lon"], e["lat"])
        elif e["type"] == "way" and "geometry" in e:
            ways[e["id"]] = e
        n = e.get("tags", {}).get("name")
        if n:
            byname.setdefault(n, []).append(e)
    return nodes, ways, byname


def element_lonlat(e):
    if e["type"] == "node":
        return e["lon"], e["lat"]
    if e["type"] == "way" and "geometry" in e:
        pts = np.array([[g["lon"], g["lat"]] for g in e["geometry"]])
        return float(pts[:, 0].mean()), float(pts[:, 1].mean())
    if "bounds" in e:
        b = e["bounds"]
        return (b["minlon"] + b["maxlon"]) / 2, (b["minlat"] + b["maxlat"]) / 2
    return None


def resolve(ref, nodes, ways, byname):
    kind, key = ref
    if kind == "node":
        return nodes[key]
    if kind == "way":
        return element_lonlat(ways[key])
    if kind == "name":
        cands = byname.get(key, [])
        # prefer polygons (buildings / areas) then nodes
        cands = sorted(cands, key=lambda e: {"way": 0, "relation": 1, "node": 2}[e["type"]])
        for e in cands:
            ll = element_lonlat(e)
            if ll:
                return ll
    raise KeyError(ref)


def water_rings(osm):
    rings = []
    for e in osm["elements"]:
        t = e.get("tags", {})
        if not (t.get("natural") == "water" or t.get("waterway") == "riverbank"):
            continue
        if e["type"] == "way" and "geometry" in e:
            rings.append(("outer", np.array([[g["lon"], g["lat"]] for g in e["geometry"]])))
        elif e["type"] == "relation":
            for m in e.get("members", []):
                if "geometry" in m:
                    rings.append((m.get("role") or "outer",
                                  np.array([[g["lon"], g["lat"]] for g in m["geometry"]])))
    return rings


def rasterise(rings_px, shape):
    img = Image.new("L", (shape[1], shape[0]), 0)
    dr = ImageDraw.Draw(img)
    for role, pts in rings_px:
        if len(pts) < 3:
            continue
        dr.polygon([tuple(p) for p in pts], fill=255 if role == "outer" else 0)
    return np.array(img) > 0


def main():
    im = np.array(Image.open(REFERENCE_IMAGE).convert("RGB")).astype(int)
    H, W = im.shape[:2]
    water_img = np.abs(im - WATER_RGB).sum(2) < 30
    # close small gaps caused by the river label text
    water_img = ndimage.binary_closing(water_img, iterations=2)

    osm = load_json(RAW / "osm.json")
    nodes, ways, byname = osm_index(osm)
    rings = water_rings(osm)
    rings_world = [(r, np.stack(lonlat_to_world_px(p[:, 0], p[:, 1], ZREF), 1)) for r, p in rings]

    # ---- 1. initial estimate from two stations (uniform scale, no rotation)
    uv = np.array([v[0] for v in STATION_ICONS.values()])
    ll = np.array([resolve(v[1], nodes, ways, byname) for v in STATION_ICONS.values()])
    XY = np.stack(lonlat_to_world_px(ll[:, 0], ll[:, 1], ZREF), 1)
    s0 = np.linalg.norm(XY[1] - XY[0]) / np.linalg.norm(uv[1] - uv[0])
    X00, Y00 = (XY - s0 * uv).mean(0)
    print(f"initial: s={s0:.5f} X0={X00:.2f} Y0={Y00:.2f}")

    def to_px(params):
        X0, Y0, s = params
        return [(r, (p - [X0, Y0]) / s) for r, p in rings_world]

    def neg_iou(params):
        m = rasterise(to_px(params), (H, W))
        inter = np.logical_and(m, water_img).sum()
        union = np.logical_or(m, water_img).sum()
        return -inter / max(union, 1)

    # ---- 2. coarse grid search then Nelder-Mead (IoU is piecewise constant,
    # so start with a grid to avoid sticking)
    best = (neg_iou((X00, Y00, s0)), (X00, Y00, s0))
    print(f"initial IoU={-best[0]:.4f}")
    for ds in np.linspace(-0.03, 0.03, 13):
        s = s0 * (1 + ds)
        for dx in np.arange(-20, 21, 4):
            for dy in np.arange(-20, 21, 4):
                p = (X00 + dx * s, Y00 + dy * s, s)
                v = neg_iou(p)
                if v < best[0]:
                    best = (v, p)
    print(f"grid IoU={-best[0]:.4f}")
    res = optimize.minimize(neg_iou, best[1], method="Nelder-Mead",
                            options={"xatol": 0.05, "fatol": 1e-5, "initial_simplex": [
                                best[1], (best[1][0] + 2 * best[1][2], best[1][1], best[1][2]),
                                (best[1][0], best[1][1] + 2 * best[1][2], best[1][2]),
                                (best[1][0], best[1][1], best[1][2] * 1.01)]})
    X0, Y0, s = res.x if res.fun <= best[0] else best[1]
    iou = -neg_iou((X0, Y0, s))
    print(f"refined: s={s:.5f} X0={X0:.2f} Y0={Y0:.2f} IoU={iou:.4f}")

    # anisotropy check: optimise sx, sy independently
    def neg_iou_aniso(p):
        X0_, Y0_, sx, sy = p
        rp = [(r, np.stack(((q[:, 0] - X0_) / sx, (q[:, 1] - Y0_) / sy), 1)) for r, q in rings_world]
        m = rasterise(rp, (H, W))
        return -np.logical_and(m, water_img).sum() / max(np.logical_or(m, water_img).sum(), 1)

    ra = optimize.minimize(neg_iou_aniso, (X0, Y0, s, s), method="Nelder-Mead",
                           options={"xatol": 0.05, "fatol": 1e-5})
    aniso_river = float(ra.x[3] / ra.x[2])
    print(f"river anisotropic fit sy/sx = {aniso_river:.4f}, IoU={-ra.fun:.4f}")
    river_fit = (float(X0), float(Y0), float(s))

    # ---- 2b. independent fit on the road network (truncated chamfer distance)
    # Roads are drawn blue-grey: fill ~(225,231,237), casing ~(194,199,208).
    r_, g_, b_ = im[..., 0], im[..., 1], im[..., 2]
    road_img = (b_ - r_ >= 8) & (r_ >= 170) & (r_ <= 232) & (g_ <= 236)
    dist = ndimage.distance_transform_edt(~road_img)
    ROAD_CLASSES = {"trunk", "primary", "secondary", "tertiary", "residential", "unclassified",
                    "living_street", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
    road_pts = []
    for e in ways.values():
        t = e.get("tags", {})
        if t.get("highway") not in ROAD_CLASSES or t.get("tunnel") or t.get("layer", "0").startswith("-"):
            continue
        p = np.array([[g["lon"], g["lat"]] for g in e["geometry"]])
        P = np.stack(lonlat_to_world_px(p[:, 0], p[:, 1], ZREF), 1)
        for a, b in zip(P[:-1], P[1:]):  # densify every ~1 image px
            n = max(int(np.linalg.norm(b - a) / s0) + 1, 2)
            road_pts.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
    road_pts = np.concatenate(road_pts)
    TRUNC = 6.0

    def road_cost(p, aniso=False):
        if aniso:
            X0_, Y0_, sx, sy = p
        else:
            X0_, Y0_, sx = p
            sy = sx
        u = (road_pts[:, 0] - X0_) / sx
        v = (road_pts[:, 1] - Y0_) / sy
        inside = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        if inside.sum() < 100:
            return TRUNC
        d = ndimage.map_coordinates(dist, [v[inside], u[inside]], order=1)
        return float(np.minimum(d, TRUNC).mean())

    c_before = road_cost(river_fit)
    rr = optimize.minimize(road_cost, river_fit, method="Nelder-Mead",
                           options={"xatol": 0.01, "fatol": 1e-6, "maxiter": 4000})
    road_fit = tuple(float(v) for v in rr.x)
    rra = optimize.minimize(lambda p: road_cost(p, True), (*road_fit, road_fit[2]), method="Nelder-Mead",
                            options={"xatol": 0.01, "fatol": 1e-6, "maxiter": 4000})
    aniso = float(rra.x[3] / rra.x[2])
    d_shift_px = math.hypot(road_fit[0] - river_fit[0], road_fit[1] - river_fit[1]) / road_fit[2]
    print(f"road chamfer: {c_before:.3f}px (river fit) -> {rr.fun:.3f}px (road fit); "
          f"road vs river offset {d_shift_px:.2f}px, scale ratio {road_fit[2] / river_fit[2]:.4f}; "
          f"road anisotropic sy/sx={aniso:.4f}")
    # Final transform: road network (many well-distributed features, sharp lines)
    X0, Y0, s = road_fit
    iou = -neg_iou((X0, Y0, s))
    print(f"final: s={s:.5f} X0={X0:.2f} Y0={Y0:.2f} river IoU={iou:.4f} road chamfer={rr.fun:.3f}px")

    def px_to_lonlat(u, v):
        return world_px_to_lonlat(X0 + np.asarray(u) * s, Y0 + np.asarray(v) * s, ZREF)

    # metres per image pixel at image centre
    clon, clat = px_to_lonlat(W / 2, H / 2)
    m_per_px = s * 2 * math.pi * 6378137 / (256 * 2 ** ZREF) * math.cos(math.radians(float(clat)))
    zoom_equiv = ZREF - math.log2(s)
    print(f"centre {float(clat):.6f},{float(clon):.6f}  {m_per_px:.3f} m/px  "
          f"(equivalent web-map zoom {zoom_equiv:.2f} @256px tiles)")

    # ---- 3. validation residuals
    validation = []
    for name, (pxy, ref) in {**STATION_ICONS, **VALIDATION_ICONS}.items():
        try:
            lon, lat = resolve(ref, nodes, ways, byname)
        except KeyError:
            print(f"  {name}: not found in OSM")
            continue
        plon, plat = px_to_lonlat(*pxy)
        ex, ey = lonlat_to_plane([lon, float(plon)], [lat, float(plat)])
        d = math.hypot(ex[1] - ex[0], ey[1] - ey[0])
        validation.append({"name": name, "image_px": pxy, "osm_lonlat": [lon, lat],
                           "image_lonlat": [float(plon), float(plat)], "residual_m": round(d, 1),
                           "used_for_fit": name in STATION_ICONS})
        print(f"  {name:12s} residual {d:6.1f} m  ({'init' if name in STATION_ICONS else 'independent'})")

    corners = {}
    for key, (u, v) in {"top_left": (0, 0), "top_right": (W, 0),
                        "bottom_right": (W, H), "bottom_left": (0, H)}.items():
        lo, la = px_to_lonlat(u, v)
        corners[key] = [round(float(lo), 7), round(float(la), 7)]
    print("corners (lon, lat):", corners)

    # study bounds in EPSG:6678 = bbox of the four image corners, rounded out
    cx, cy = lonlat_to_plane([c[0] for c in corners.values()], [c[1] for c in corners.values()])
    MARGIN = 40.0  # metres of terrain beyond the image frame, avoids hard edge right at the frame
    step = 10.0
    xmin = math.floor((min(cx) - MARGIN) / step) * step
    xmax = math.ceil((max(cx) + MARGIN) / step) * step
    ymin = math.floor((min(cy) - MARGIN) / step) * step
    ymax = math.ceil((max(cy) + MARGIN) / step) * step
    ox = round((xmin + xmax) / 2 / 10) * 10
    oy = round((ymin + ymax) / 2 / 10) * 10
    olon, olat = plane_to_lonlat(ox, oy)
    out = {
        "image": {"file": "reference/target_map.png", "width": W, "height": H,
                  "projection": "Web Mercator (EPSG:3857), north-up",
                  "transform": {"zoom_ref": ZREF, "X0": X0, "Y0": Y0, "scale": s,
                                "note": "worldpx(zoom_ref) = (X0 + u*scale, Y0 + v*scale)"},
                  "metres_per_pixel": m_per_px, "equivalent_zoom": zoom_equiv,
                  "corners_lonlat": corners,
                  "corners_plane": {k: [round(a, 2), round(b, 2)] for k, a, b in zip(corners, cx, cy)},
                  "centre_lonlat": [float(clon), float(clat)]},
        "fit": {"method": "1) max IoU of image water mask vs OSM water polygons, "
                          "2) refined by truncated chamfer distance of OSM road centrelines to image road pixels",
                "river_iou": iou, "road_chamfer_px": float(rr.fun),
                "road_chamfer_m": float(rr.fun) * m_per_px,
                "river_fit": river_fit, "road_fit": road_fit,
                "river_vs_road_offset_px": d_shift_px,
                "anisotropy_sy_over_sx": aniso, "anisotropy_river": aniso_river,
                "validation": validation},
        "plane": {"epsg": 6678, "bounds": [xmin, ymin, xmax, ymax], "margin_m": MARGIN,
                  "origin": [ox, oy], "origin_lonlat": [olon, olat]},
    }
    save_json(PROCESSED / "georef.json", out)
    print(f"plane bounds {xmin},{ymin} .. {xmax},{ymax}  ({xmax - xmin:.0f} x {ymax - ymin:.0f} m) origin {ox},{oy}")

    # overlay image for visual check: OSM water outlines in red over the map
    ov = Image.open(REFERENCE_IMAGE).convert("RGB")
    dr = ImageDraw.Draw(ov)
    for r, p in to_px((X0, Y0, s)):
        dr.line([tuple(q) for q in p], fill=(230, 20, 20), width=2)
    uv_roads = (road_pts - [X0, Y0]) / s
    for q in uv_roads[::2]:
        dr.point((float(q[0]), float(q[1])), fill=(255, 120, 0))
    for v in validation:
        lon, lat = v["osm_lonlat"]
        X, Y = lonlat_to_world_px(lon, lat, ZREF)
        u, w = (X - X0) / s, (Y - Y0) / s
        dr.ellipse([u - 5, w - 5, u + 5, w + 5], outline=(255, 0, 0), width=2)
    ov.save(PROCESSED / "georef_overlay.png")


if __name__ == "__main__":
    main()
