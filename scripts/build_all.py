"""Run the whole preprocessing pipeline in order.

    python3 scripts/build_all.py            # use cached downloads where present
    python3 scripts/build_all.py --refetch  # re-download OSM (DEM / PLATEAU caches are kept)

Steps
  1 fetch_osm          OpenStreetMap extract (Overpass)
  2 georeference       image -> lon/lat, study bounds in EPSG:6678
  3 download_dem       GSI elevation tiles (DEM1A/5A/5B/5C/10B)
  4 build_dem          merge + reproject to a 1 m grid
  5 generate_water     water-surface profile, estimated bed, water meshes
  6 generate_terrain   adaptive terrain meshes (high/low) + heightmap
  7 fetch_plateau      PLATEAU LOD1 building files (range requests)
  8 generate_buildings
  9 generate_roads     roads (per terrain level) + bridges
 10 generate_landcover landcover texture + minimap
 11 export_metadata    public/assets/metadata.json
 12 validate_data      VALIDATION.md (browser_check.cjs results are merged if present)
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["fetch_osm", "georeference", "download_dem", "build_dem", "generate_water", "generate_terrain",
         "fetch_plateau", "generate_buildings", "generate_roads", "generate_landcover", "export_metadata",
         "validate_data"]


def main():
    refetch = "--refetch" in sys.argv
    for s in STEPS:
        t0 = time.time()
        args = [sys.executable, str(HERE / f"{s}.py")]
        if s == "fetch_osm" and refetch:
            args.append("--force")
        print(f"\n=== {s} ===", flush=True)
        subprocess.run(args, check=True, cwd=HERE.parent)
        print(f"--- {s} done in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
