import type { Metadata } from './assets';

/**
 * World space: X = east, Y = elevation (m, T.P.), Z = south, 1 unit = 1 m.
 * World (0,0) = EPSG:6678 point `origin`. Conversions to/from geographic
 * coordinates use 2nd-order polynomials fitted with pyproj during
 * preprocessing (fit residual < 1 mm over the study area).
 */
export class Coordinates {
  private lonC: number[];
  private latC: number[];
  private invX: number[];
  private invZ: number[];
  private ref: [number, number];
  readonly origin: [number, number];

  constructor(meta: Metadata) {
    this.lonC = meta.lonlat_fit.lon;
    this.latC = meta.lonlat_fit.lat;
    this.invX = meta.lonlat_fit.inv_x;
    this.invZ = meta.lonlat_fit.inv_z;
    this.ref = meta.lonlat_fit.ref_lonlat;
    this.origin = meta.origin;
  }

  private static poly(c: number[], a: number, b: number): number {
    // terms: 1, a, b, a^2, ab, b^2
    return c[0] + c[1] * a + c[2] * b + c[3] * a * a + c[4] * a * b + c[5] * b * b;
  }

  /** world (x, z) -> [lon, lat] (JGD2011) */
  toLonLat(x: number, z: number): [number, number] {
    const a = x / 1000;
    const b = z / 1000;
    return [Coordinates.poly(this.lonC, a, b), Coordinates.poly(this.latC, a, b)];
  }

  /** [lon, lat] -> world (x, z) */
  toWorld(lon: number, lat: number): [number, number] {
    const a = (lon - this.ref[0]) * 100;
    const b = (lat - this.ref[1]) * 100;
    return [Coordinates.poly(this.invX, a, b), Coordinates.poly(this.invZ, a, b)];
  }

  /** world (x, z) -> EPSG:6678 (E, N) */
  toPlane(x: number, z: number): [number, number] {
    return [x + this.origin[0], -z + this.origin[1]];
  }
}

export function formatLonLat(lon: number, lat: number): string {
  return `${lat.toFixed(6)}°N, ${lon.toFixed(6)}°E`;
}
