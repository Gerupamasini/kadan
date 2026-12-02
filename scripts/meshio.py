"""Compact binary mesh bundles for the browser.

A bundle is one .bin file holding several meshes back to back. Each mesh is
described in metadata.json:

    {"name", "offset": [ox, oy, oz] (world m), "step": 0.01,
     "vertexCount", "indexCount", "position": [byteOffset, "u16"],
     "normal": [byteOffset, "i8"] | null, "color": [byteOffset, "u8"] | null,
     "index": [byteOffset, "u16"|"u32"], "bbox": [...]}

Positions are quantised relative to ``offset`` (uint16 x3) with ``step`` = 1 cm,
or coarser for meshes larger than 650 m (step = extent / 65000, e.g. 2.7 cm for
1.7 km). The mesh is rendered with ``mesh.position = offset``, ``mesh.scale = step``.
Normals are int8 x3 (normalized), colours uint8 x3 (normalized).
All arrays are 4-byte aligned.
"""
from __future__ import annotations

import numpy as np

STEP = 0.01


class Bundle:
    def __init__(self):
        self.parts: list[bytes] = []
        self.size = 0
        self.meshes = []

    def _add(self, arr: np.ndarray) -> int:
        b = arr.tobytes()
        off = self.size
        pad = (-len(b)) % 4
        self.parts.append(b + b"\0" * pad)
        self.size += len(b) + pad
        return off

    def add_mesh(self, name, pos, idx, normals=None, colors=None, extra=None):
        """pos: (N,3) float world coords (X east, Y up, Z south). idx: (M,3) int."""
        pos = np.asarray(pos, np.float64)
        idx = np.asarray(idx, np.int64).reshape(-1)
        if len(idx) == 0:
            return None
        lo = np.floor(pos.min(0) * 100) / 100
        ext = float((pos - lo).max())
        step = max(STEP, np.ceil(ext / 65000 * 1000) / 1000)
        q = np.round((pos - lo) / step)
        assert q.max() <= 65535
        d = {"name": name, "offset": lo.round(2).tolist(), "step": step,
             "vertexCount": int(len(pos)), "indexCount": int(len(idx)),
             "bbox": [*pos.min(0).round(2).tolist(), *pos.max(0).round(2).tolist()]}
        d["position"] = [self._add(q.astype(np.uint16)), "u16"]
        if normals is not None:
            n = np.asarray(normals, np.float64)
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            d["normal"] = [self._add(np.round(n * 127).astype(np.int8)), "i8"]
        if colors is not None:
            d["color"] = [self._add(np.clip(np.round(np.asarray(colors) * 255), 0, 255).astype(np.uint8)), "u8"]
        if len(pos) < 65536:
            d["index"] = [self._add(idx.astype(np.uint16)), "u16"]
        else:
            d["index"] = [self._add(idx.astype(np.uint32)), "u32"]
        if extra:
            d.update(extra)
        self.meshes.append(d)
        return d

    def write(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            for p in self.parts:
                f.write(p)
        return {"file": path.name, "bytes": self.size, "meshes": self.meshes}


def vertex_normals(pos, tri):
    """Area-weighted vertex normals (Y up)."""
    p = np.asarray(pos, np.float64)
    t = np.asarray(tri, np.int64).reshape(-1, 3)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return n


def orient_up(pos, tri):
    """Make every triangle counter-clockwise when seen from +Y (three.js front face)."""
    p = np.asarray(pos)
    t = np.asarray(tri).reshape(-1, 3).copy()
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    ny = (b[:, 2] - a[:, 2]) * (c[:, 0] - a[:, 0]) - (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2])
    flip = ny < 0
    t[flip] = t[flip][:, [0, 2, 1]]
    return t
