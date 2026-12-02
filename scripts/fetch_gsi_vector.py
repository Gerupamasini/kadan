"""GSI optimal vector tiles (最適化ベクトルタイル) -> mapped cliff lines.

Layer TpgphLine (地形表記線), z16, cached in data/raw/gsi_vector/. Codes used
(GSI optbv_featurecodes, class 75):
    7501 土崖（コンクリート、堅固な石積等斜面）   7502 土崖（同 でない斜面）
    7509 土崖（不明）   7511 岩崖   7512 岩
Output: data/raw/gsi_vector/tpgph_lines.json  [{code, lonlat:[[lon,lat],...]}]
Source: https://github.com/gsi-cyberjapan/optimal_bvmap (国土地理院)
"""
from __future__ import annotations

import json

import mapbox_vector_tile as mvt

from common import RAW, http_get, load_georef, plane_to_lonlat, tile_range, world_px_to_lonlat

Z = 16
URL = "https://cyberjapandata.gsi.go.jp/xyz/optimal_bvmap-v1/{z}/{x}/{y}.pbf"


def main():
    g = load_georef()
    xmin, ymin, xmax, ymax = g["plane"]["bounds"]
    lons, lats = plane_to_lonlat([xmin, xmax, xmin, xmax], [ymin, ymin, ymax, ymax])
    tx0, ty0, tx1, ty1 = tile_range(min(lons), min(lats), max(lons), max(lats), Z)
    out = RAW / "gsi_vector"
    out.mkdir(parents=True, exist_ok=True)
    feats, counts = [], {}
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            p = out / f"{Z}_{tx}_{ty}.pbf"
            if not p.exists():
                p.write_bytes(http_get(URL.format(z=Z, x=tx, y=ty)) or b"")
            b = p.read_bytes()
            if not b:
                continue
            layer = mvt.decode(b, default_options={"y_coord_down": True}).get("TpgphLine")
            if not layer:
                continue
            ext = layer["extent"]
            for f in layer["features"]:
                code = f["properties"].get("vt_code")
                counts[code] = counts.get(code, 0) + 1
                geom = f["geometry"]
                lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
                for ln in lines:
                    pts = [world_px_to_lonlat((tx + x / ext) * 256, (ty + y / ext) * 256, Z) for x, y in ln]
                    feats.append({"code": code, "lonlat": [[float(a), float(c)] for a, c in pts]})
    with open(out / "tpgph_lines.json", "w") as fh:
        json.dump(feats, fh)
    print(f"tiles z{Z} {tx0}-{tx1} x {ty0}-{ty1}; TpgphLine segments by code: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
