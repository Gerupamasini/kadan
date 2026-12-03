import * as THREE from 'three';

/** Sendai (study area centre), JST. */
export const SENDAI = { lat: 38.2543, lon: 140.861, tz: 9 };

/**
 * NOAA solar position approximation (as used in Gerupamasini/shrine
 * src/engine/sun.ts). date 'YYYY-MM-DD', hours local time (decimal).
 * Returns azimuth (deg from north, clockwise) and apparent elevation (deg,
 * including standard refraction near the horizon).
 */
export function solarPosition(date: string, hours: number, lat = SENDAI.lat, lon = SENDAI.lon, tz = SENDAI.tz) {
  const [y, m, d] = date.split('-').map(Number);
  const day = Math.floor((Date.UTC(y, m - 1, d) - Date.UTC(y, 0, 1)) / 86400000) + 1;
  const g = ((2 * Math.PI) / 365) * (day - 1 + (hours - 12) / 24);
  const eqt = 229.18 * (0.000075 + 0.001868 * Math.cos(g) - 0.032077 * Math.sin(g) - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g));
  const decl = 0.006918 - 0.399912 * Math.cos(g) + 0.070257 * Math.sin(g) - 0.006758 * Math.cos(2 * g) +
    0.000907 * Math.sin(2 * g) - 0.002697 * Math.cos(3 * g) + 0.00148 * Math.sin(3 * g);
  const tst = hours * 60 + eqt + 4 * lon - 60 * tz;
  const ha = THREE.MathUtils.degToRad(tst / 4 - 180);
  const phi = THREE.MathUtils.degToRad(lat);
  const cosZ = Math.sin(phi) * Math.sin(decl) + Math.cos(phi) * Math.cos(decl) * Math.cos(ha);
  const zen = Math.acos(THREE.MathUtils.clamp(cosZ, -1, 1));
  const az = Math.atan2(Math.sin(ha), Math.cos(ha) * Math.sin(phi) - Math.tan(decl) * Math.cos(phi)) + Math.PI;
  let el = 90 - THREE.MathUtils.radToDeg(zen);
  if (el > -1) el += 1.02 / Math.tan(THREE.MathUtils.degToRad(el + 10.3 / (el + 5.11))) / 60; // Bennett refraction
  return { azimuth: (THREE.MathUtils.radToDeg(az) + 360) % 360, elevation: el };
}

/** World direction towards the sun (X east, Y up, Z south). */
export function sunDirection(azimuthDeg: number, elevationDeg: number, out = new THREE.Vector3()): THREE.Vector3 {
  const az = THREE.MathUtils.degToRad(azimuthDeg);
  const el = THREE.MathUtils.degToRad(elevationDeg);
  return out.set(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el));
}

/**
 * Direct sunlight after atmospheric extinction: Kasten-Young air mass and
 * per-channel optical depths (Rayleigh + aerosol) -> reddening at low sun.
 * color is normalised (max channel 1); intensity is the transmitted fraction.
 */
export function sunlight(elevationDeg: number) {
  const el = Math.max(elevationDeg, 0);
  const airmass = 1 / (Math.sin(THREE.MathUtils.degToRad(el) + 1e-4) + 0.50572 * Math.pow(el + 6.07995, -1.6364));
  const tau = [0.1, 0.17, 0.3];
  const c = tau.map((t) => Math.exp(-t * airmass));
  const max = Math.max(...c);
  const fade = THREE.MathUtils.smoothstep(elevationDeg, -1.0, 2.0);
  return { color: new THREE.Color(c[0] / max, c[1] / max, c[2] / max), intensity: max * fade, airmass };
}

/** Local time (h) when the sun's upper limb crosses the horizon ('rise' or 'set'). */
export function sunEvent(date: string, kind: 'rise' | 'set'): number {
  const target = -0.27; // apparent centre elevation when the upper limb touches the horizon
  let lo = kind === 'rise' ? 3 : 12;
  let hi = kind === 'rise' ? 12 : 21;
  for (let i = 0; i < 40; i++) {
    const mid = (lo + hi) / 2;
    const e = solarPosition(date, mid).elevation;
    if ((kind === 'rise' && e < target) || (kind === 'set' && e > target)) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

export function formatHours(h: number): string {
  const m = Math.round(h * 60);
  return `${String(Math.floor(m / 60) % 24).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`;
}
