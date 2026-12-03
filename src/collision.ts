import type { Metadata } from './assets';
import { fetchBinary } from './assets';

/**
 * Ground elevation lookup on the preprocessed DEM grid (heightmap.bin:
 * uint16 centimetres above `base` in bits 0-14, bit 15 = water surface,
 * row-major, row 0 = north edge, 2 m spacing).
 * Bilinear interpolation; positions outside the grid are clamped to the edge.
 * Used for ground-following, fly-mode terrain clearance and the HUD — never a
 * per-frame raycast against the meshes.
 */
export class HeightField {
  readonly nx: number;
  readonly nz: number;
  readonly res: number;
  readonly x0: number;
  readonly z0: number;
  private data: Float32Array;
  private water: Uint8Array;

  constructor(meta: Metadata['heightmap'], raw: ArrayBuffer) {
    this.nx = meta.nx;
    this.nz = meta.nz;
    this.res = meta.res;
    this.x0 = meta.x0;
    this.z0 = meta.z0;
    const u = new Uint16Array(raw);
    this.data = new Float32Array(u.length);
    this.water = new Uint8Array(u.length);
    for (let i = 0; i < u.length; i++) {
      const v = u[i];
      this.data[i] = meta.base + (v & 0x7fff) * meta.scale;
      this.water[i] = v >> 15;
    }
  }

  /** Raw heights (row-major, row 0 = north edge), for the sun-shadow sweep. */
  get heights(): Float32Array {
    return this.data;
  }

  /** True when the nearest grid cell is a water surface (river / pond). */
  isWater(x: number, z: number): boolean {
    const i = Math.round((x - this.x0) / this.res);
    const j = Math.round((z - this.z0) / this.res);
    if (i < 0 || j < 0 || i >= this.nx || j >= this.nz) return false;
    return this.water[j * this.nx + i] === 1;
  }

  static async load(meta: Metadata['heightmap'], onProgress?: (n: number) => void): Promise<HeightField> {
    return new HeightField(meta, await fetchBinary(meta.file, onProgress));
  }

  /** Bilinear ground elevation (m) at world x, z. */
  height(x: number, z: number): number {
    let fx = (x - this.x0) / this.res;
    let fz = (z - this.z0) / this.res;
    fx = Math.min(Math.max(fx, 0), this.nx - 1.0001);
    fz = Math.min(Math.max(fz, 0), this.nz - 1.0001);
    const i = Math.floor(fx);
    const j = Math.floor(fz);
    const tx = fx - i;
    const tz = fz - j;
    const d = this.data;
    const k = j * this.nx + i;
    const a = d[k];
    const b = d[k + 1];
    const c = d[k + this.nx];
    const e = d[k + this.nx + 1];
    return (a * (1 - tx) + b * tx) * (1 - tz) + (c * (1 - tx) + e * tx) * tz;
  }

  /** Maximum ground elevation sampled along a segment (for fast-motion clearance). */
  maxAlong(x0: number, z0: number, x1: number, z1: number): number {
    const len = Math.hypot(x1 - x0, z1 - z0);
    const n = Math.max(1, Math.ceil(len / this.res));
    let m = -Infinity;
    for (let s = 0; s <= n; s++) {
      const t = s / n;
      m = Math.max(m, this.height(x0 + (x1 - x0) * t, z0 + (z1 - z0) * t));
    }
    return m;
  }

  get extent(): [number, number, number, number] {
    return [this.x0, this.z0, this.x0 + (this.nx - 1) * this.res, this.z0 + (this.nz - 1) * this.res];
  }
}
