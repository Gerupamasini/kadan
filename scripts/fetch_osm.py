"""Download OpenStreetMap data for the study area (with margin) via Overpass.

Output: data/raw/osm.json  (Overpass JSON, ``out geom``)

The public overpass-api.de endpoint is tried first; mirrors are used as
fallbacks. The result is cached; delete the file to force a re-download.
"""
from __future__ import annotations

import json
import sys

from common import RAW, http_get

# generous bbox around the target map (S, W, N, E); georeference.py crops later
BBOX = (38.236, 140.842, 38.270, 140.885)

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

QUERY = """
[out:json][timeout:300][bbox:{s},{w},{n},{e}];
(
  way;
  relation["type"="multipolygon"];
  relation["type"="route"]["route"="subway"];
  node["name"];
  node["railway"="station"];
);
out geom;
"""


def main():
    out = RAW / "osm.json"
    if out.exists() and "--force" not in sys.argv:
        print(f"cached: {out}")
        return
    q = QUERY.format(s=BBOX[0], w=BBOX[1], n=BBOX[2], e=BBOX[3])
    for ep in ENDPOINTS:
        try:
            print(f"querying {ep} ...")
            data = http_get(ep, data={"data": q}, timeout=400, retries=2)
            j = json.loads(data)
            out.write_bytes(data)
            print(f"saved {out} ({len(data)/1e6:.1f} MB, {len(j['elements'])} elements, "
                  f"osm_base={j.get('osm3s', {}).get('timestamp_osm_base')})")
            return
        except Exception as e:  # noqa: BLE001
            print(f"  failed: {e}")
    raise SystemExit("all Overpass endpoints failed")


if __name__ == "__main__":
    main()
