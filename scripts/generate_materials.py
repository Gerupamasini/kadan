"""Surface-material masks for the terrain shader + local mesh tolerance map.

Output public/assets/materials.png (1 m, aligned with the DEM grid / landcover):
    R  石垣 (castle / Zuihoden stone walls)   OSM barrier=retaining_wall|wall inside
                                               historic precincts, on steep faces
    G  露岩の崖 (exposed rock / strata)       see below
    B  擁壁 (other retaining walls, concrete)  OSM barrier=retaining_wall elsewhere

Exposed rock (G) combines, on faces steeper than ROCK_MIN_SLOPE:
  * GSI vector tiles 地形表記線 vt_code 7511 岩崖 / 7512 岩 (rock cliff / rock)
  * OSM natural=cliff | bare_rock
  * orthophoto: steep and not vegetated (excess-green < 0.03, not dark)
  * very steep natural faces (>= 55 deg, outside built-up areas), where a soil
    and vegetation cover cannot persist -- an inference, reported as such
Built-up areas (near buildings / roads) are excluded from G: steep faces there
are walls and road cuts, not outcrops.

The strata *banding* drawn by the shader on G is an illustration consistent
with the mapped lithology (GSJ Seamless Geological Map: N3_sbs, sandstone and
sandstone-mudstone alternation, Messinian-Pliocene); layer thicknesses and
positions are not measured.

Wall geometry is NOT reshaped: castle walls here sit on hillsides and merge
with the natural slope below, so a 1 m DEM cannot separate wall from slope.
The measured DEM is kept and meshed at TOL_FEATURE inside the masks.

Also writes data/processed/tolerance_map.npy: TOL_FEATURE inside the masks
(dilated), used by generate_terrain.py to keep walls and cliffs at the full
DEM resolution.
"""
from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from common import ASSETS, PROCESSED, RAW, lonlat_to_plane, save_json
from geo_grid import Grid, area_polygons, osm_elements, way_xy

ROCK_MIN_SLOPE = 40.0
VERY_STEEP = 55.0
WALL_REACH_M = 7.0
TOL_FEATURE = 0.2
TOL_DEFAULT = 0.5


# historic precincts whose walls are dry-stone 石垣
PRECINCT_SEEDS = [
    ("way", 60100947, 160.0),             # 仙台城 本丸
    ("lonlat", (140.8556935, 38.2571372), 90.0),   # 大手門脇櫓
    ("lonlat", (140.8661876, 38.2507946), 140.0),  # 瑞鳳殿・経ヶ峯伊達家墓所
]


def raster_lines(G, lines, width_px=1):
    img = Image.new("L", (G.nx, G.ny), 0)
    dr = ImageDraw.Draw(img)
    for xy in lines:
        c, r = G.to_grid(xy[:, 0], xy[:, 1])
        if len(c) >= 2:
            dr.line(list(zip(c.tolist(), r.tolist())), fill=255, width=width_px)
    return np.array(img) > 0


def main():
    G = Grid()
    H = np.load(PROCESSED / "dem_filled.npy").astype(np.float64)
    src = np.load(PROCESSED / "dem_source.npy")
    water = src == 9
    gy, gx = np.gradient(ndimage.uniform_filter(H, 3))
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    el = osm_elements()
    ways = {e["id"]: e for e in el if e["type"] == "way" and "geometry" in e}

    # ------------------------------------------------ precincts
    seeds = []
    for kind, ref, buf in PRECINCT_SEEDS:
        if kind == "way":
            seeds.append(Polygon(way_xy(ways[ref])).buffer(buf))
        else:
            x, y = lonlat_to_plane(*ref)
            seeds.append(Point(float(x), float(y)).buffer(buf))
    precinct = unary_union(seeds)

    stone_lines, concrete_lines = [], []
    for e in ways.values():
        t = e.get("tags", {})
        if t.get("barrier") not in ("retaining_wall", "wall", "city_wall") and t.get("historic") != "citywalls":
            continue
        xy = way_xy(e)
        from shapely.geometry import LineString
        if precinct.intersects(LineString(xy)):
            stone_lines.append(xy)
        elif t.get("barrier") == "retaining_wall":
            concrete_lines.append(xy)

    photo = np.load(PROCESSED / "photo_on_grid.npy").astype(np.float64)
    s_ = photo.sum(-1) + 1e-6
    exg = (2 * photo[..., 1] - photo[..., 0] - photo[..., 2]) / s_
    veg_photo = ndimage.uniform_filter(exg, 3) > 0.05

    def wall_mask(lines):
        line = raster_lines(G, lines, 2)
        dist = ndimage.distance_transform_edt(~line)
        # walls sit on hillsides: beyond 3 m from the mapped line only where the photo shows no vegetation
        near = (dist <= 3.0) | ((dist <= WALL_REACH_M) & ~veg_photo)
        m = near & (slope >= 30) & ~water
        # keep only steep cells connected to the line itself
        lab, n = ndimage.label(m | line)
        ids = np.unique(lab[line])
        return np.isin(lab, ids[ids > 0]) & m

    stone = wall_mask(stone_lines)
    concrete = wall_mask(concrete_lines) & ~stone


    # ------------------------------------------------ built-up mask (no natural outcrops there)
    built = np.zeros_like(water)
    bpolys = [(e, h) for t, e, h in area_polygons(el, lambda t: "building" in t)]
    built |= G.rasterize(bpolys) > 0
    road_lines = [way_xy(e) for e in ways.values() if e.get("tags", {}).get("highway") in (
        "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "service", "motorway",
        "living_street", "trunk_link", "motorway_link")]
    built |= raster_lines(G, road_lines, 3)
    built = ndimage.distance_transform_edt(~built) <= 12

    # ------------------------------------------------ exposed rock
    gsi = json.load(open(RAW / "gsi_vector" / "tpgph_lines.json"))
    rock_lines = []
    for f in gsi:
        if f["code"] in (7511, 7512):
            ll = np.array(f["lonlat"])
            x, y = lonlat_to_plane(ll[:, 0], ll[:, 1])
            rock_lines.append(np.stack([np.asarray(x), np.asarray(y)], 1))
    for e in ways.values():
        if e.get("tags", {}).get("natural") in ("cliff", "bare_rock"):
            rock_lines.append(way_xy(e))
    mapped = ndimage.distance_transform_edt(~raster_lines(G, rock_lines, 2)) <= 14

    bright = photo.mean(-1)
    bare = (exg < 0.03) & (bright > 75)

    steep = slope >= ROCK_MIN_SLOPE
    w_mapped = mapped & steep
    w_photo = bare & steep & ~built
    w_photo = ndimage.binary_opening(w_photo, iterations=1)
    # very steep natural faces: weight ramps 50..62 deg; require a face of >= 4 m relief
    vs = (slope >= VERY_STEEP) & ~built
    lab, n = ndimage.label(vs)
    if n:
        hmax = ndimage.maximum(H, lab, np.arange(1, n + 1))
        hmin = ndimage.minimum(H, lab, np.arange(1, n + 1))
        tall = np.isin(lab, np.where((hmax - hmin) >= 4.0)[0] + 1)
    else:
        tall = vs
    ramp = np.clip((slope - 50.0) / 12.0, 0, 1)
    # slope alone is weak evidence: keep it only where the photo shows no canopy
    not_veg = np.clip((0.06 - ndimage.uniform_filter(exg, 5)) / 0.06, 0, 1)
    rock = np.maximum.reduce([w_mapped.astype(float), w_photo.astype(float), ramp * tall * not_veg])
    rock[stone | concrete | water] = 0
    rock = ndimage.gaussian_filter(rock, 0.8)

    feather = lambda m: np.clip(ndimage.gaussian_filter(m.astype(float), 0.7) * 1.4, 0, 1)  # noqa: E731
    R = feather(stone)
    B = feather(concrete) * (1 - R)
    Gc = np.clip(rock, 0, 1) * (1 - np.maximum(R, B))
    img = np.stack([R, Gc, B], -1)
    Image.fromarray((img * 255).round().astype(np.uint8), "RGB").save(ASSETS / "materials.png", optimize=True)

    x0, z0 = G.to_world(G.xmin - 0.5 * G.res, G.ymax + 0.5 * G.res)
    desc = {"file": "materials.png", "x0": float(x0), "z0": float(z0), "width": G.nx * G.res, "height": G.ny * G.res,
            "channels": {"r": "石垣", "g": "露岩の崖", "b": "擁壁"}}
    feat = (stone | concrete | (rock > 0.3))
    tol = np.where(ndimage.binary_dilation(feat, iterations=2), TOL_FEATURE, TOL_DEFAULT).astype(np.float32)
    np.save(PROCESSED / "tolerance_map.npy", tol)
    stats = {"stone_wall_m2": int(stone.sum()), "concrete_wall_m2": int(concrete.sum()),
             "exposed_rock_m2": int((rock > 0.5).sum()),
             "rock_from_mapped_lines_m2": int((w_mapped & (rock > 0.5)).sum()),
             "rock_from_photo_m2": int((w_photo & (rock > 0.5)).sum()),
             "rock_from_slope_only_m2": int(((ramp * tall * not_veg > 0.5) & ~w_mapped & ~w_photo).sum()),
             "stone_wall_lines": len(stone_lines), "concrete_wall_lines": len(concrete_lines),
             "rock_lines": len(rock_lines), "tolerance_feature_m": TOL_FEATURE,
             "tolerance_feature_area_m2": int((tol < TOL_DEFAULT).sum()),
             "lithology": "GSJ Seamless 1:200k N3_sbs 砂岩，砂岩泥岩互層ないし砂岩・泥岩（中新世メッシニアン期〜鮮新世）"}
    print(stats, f"{(ASSETS / 'materials.png').stat().st_size // 1024} KB")
    save_json(PROCESSED / "materials.json", {"asset": desc, "stats": stats})


if __name__ == "__main__":
    main()
