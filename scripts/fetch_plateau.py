"""Fetch PLATEAU (仙台市 2024, CityGML v4) building files for the study area only.

The city package is a 1.6 GB ZIP. The host supports HTTP Range requests, so the
ZIP central directory is read remotely and only the udx/bldg/*.gml members of
the third-order mesh cells (3次メッシュ) that intersect the study area are
downloaded (a few MB each) into data/raw/plateau/.

Source: https://www.geospatial.jp/ckan/dataset/plateau-04100-sendai-shi-2024
License: PLATEAU Site Policy (CC BY 4.0 compatible) -- attribution required.
"""
from __future__ import annotations

import io
import math
import zipfile

import requests

from common import RAW, USER_AGENT, load_georef, save_json

URL = ("https://assets.cms.plateau.reearth.io/assets/33/3feee9-fb3f-4c08-8f19-a45c75700e6d/"
       "04100_sendai-shi_city_2024_citygml_1_op.zip")
DATASET = "https://www.geospatial.jp/ckan/dataset/plateau-04100-sendai-shi-2024"
OUT = RAW / "plateau"


class RangeFile(io.RawIOBase):
    BLOCK = 1 << 20

    def __init__(self, url):
        self.url = url
        self.s = requests.Session()
        self.s.headers["User-Agent"] = USER_AGENT
        r = self.s.head(url, timeout=60, allow_redirects=True)
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.cache = {}
        self.fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            a = i * self.BLOCK
            b = min(a + self.BLOCK, self.size) - 1
            for attempt in range(5):
                try:
                    r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                    if r.status_code == 206:
                        break
                except requests.RequestException:
                    pass
            else:
                raise IOError("range request failed")
            self.cache[i] = r.content
            self.fetched += len(r.content)
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        out = memoryview(b)
        done = 0
        while done < n:
            i = (self.pos + done) // self.BLOCK
            blk = self._block(i)
            o = (self.pos + done) - i * self.BLOCK
            k = min(len(blk) - o, n - done)
            out[done:done + k] = blk[o:o + k]
            done += k
        self.pos += n
        return n


def mesh3_codes(lon0, lat0, lon1, lat1):
    codes = set()
    lat = lat0
    while lat <= lat1 + 1e-9:
        lon = lon0
        while lon <= lon1 + 1e-9:
            p = int(lat * 1.5)
            u = int(lon - 100)
            q = int((lat * 1.5 - p) * 8)
            v = int((lon - 100 - u) * 8)
            r = int(((lat * 1.5 - p) * 8 - q) * 10)
            w = int(((lon - 100 - u) * 8 - v) * 10)
            codes.add(f"{p:02d}{u:02d}{q}{v}{r}{w}")
            lon = min(lon + 0.004, lon1) if lon < lon1 else lon1 + 1
        lat = min(lat + 0.003, lat1) if lat < lat1 else lat1 + 1
    return sorted(codes)


def main():
    from common import plane_to_lonlat
    g = load_georef()
    xmin, ymin, xmax, ymax = g["plane"]["bounds"]
    lons, lats = plane_to_lonlat([xmin, xmax, xmin, xmax], [ymin, ymin, ymax, ymax])
    codes = mesh3_codes(min(lons), min(lats), max(lons), max(lats))
    print("3rd mesh cells:", codes)
    OUT.mkdir(parents=True, exist_ok=True)
    rf = RangeFile(URL)
    z = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20))
    names = [n for n in z.namelist() if ("/udx/bldg/" in n or n.startswith("udx/bldg/")) and n.endswith(".gml")]
    print(f"zip {rf.size / 1e9:.2f} GB, {len(z.namelist())} entries, {len(names)} bldg files")
    got = []
    for n in names:
        base = n.rsplit("/", 1)[-1]
        if not any(base.startswith(c + "_") for c in codes):
            continue
        dst = OUT / base
        if not dst.exists():
            dst.write_bytes(z.read(n))
        got.append({"member": n, "file": dst.name, "bytes": dst.stat().st_size})
        print(f"  {base}: {dst.stat().st_size / 1e6:.1f} MB")
    print(f"downloaded {rf.fetched / 1e6:.1f} MB via range requests")
    save_json(OUT / "manifest.json", {"source": DATASET, "zip": URL, "mesh3": codes, "files": got})


if __name__ == "__main__":
    main()
