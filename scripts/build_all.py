"""Run the whole preprocessing pipeline in order.

    python3 scripts/build_all.py            # use cached downloads where present
    python3 scripts/build_all.py --refetch  # re-download OSM (DEM / PLATEAU caches are kept)

Steps
  1 fetch_osm          OpenStreetMap extract (Overpass)
  2 georeference       image -> lon/lat, study bounds in EPSG:6678
  3 download_dem       GSI elevation tiles (DEM1A/5A/5B/5C/10B)
  4 build_dem          merge + reproject to a 1 m grid
  5 generate_water     water-surface profile, estimated bed, water meshes
  6 download_photo     GSI orthophoto -> ground colour texture
  7 fetch_gsi_vector   GSI vector tiles: mapped cliff lines (岩崖・土崖)
  8 generate_materials stone wall / exposed rock / retaining wall masks, local tolerance
  9 generate_terrain   adaptive terrain meshes (high/low) + heightmap
 10 fetch_plateau      PLATEAU LOD1 building files (range requests)
 11 generate_buildings
 12 generate_roads     roads (per terrain level) + bridges
 13 generate_landcover landcover texture + minimap
 14 fetch_canopy       Meta/WRI 1 m canopy height model (COG range reads, needs rasterio)
 15 generate_vegetation trees of the 写実 map
 16 export_metadata    public/assets/metadata.json
 17 validate_data      VALIDATION.md (browser_check.cjs results are merged if present)
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["fetch_osm", "georeference", "download_dem", "build_dem", "generate_water", "download_photo",
         "fetch_gsi_vector", "generate_materials", "generate_terrain",
         "fetch_plateau", "generate_buildings", "generate_roads", "generate_landcover",
         "fetch_canopy", "generate_vegetation", "export_metadata",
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
