import * as THREE from 'three';
import type { BundleDesc } from './assets';
import { patchLambert } from './environment';
import { FeatureLayer } from './layers';

/**
 * Buildings with lit windows at dusk and at night.
 *
 * The LOD1 blocks carry no facade data, so windows are drawn procedurally in
 * the building shader. At load time every wall quad (scripts/generate_buildings.py
 * writes each wall as 4 consecutive vertices: a-base, b-base, b-top, a-top, and
 * the roof after the walls) gets wall-local coordinates: metres along the wall,
 * metres above the block base, wall length and height, plus a random seed for
 * the building and the wall. The shader divides each wall into floors and bays,
 * and lights a time-dependent share of the windows (homes: warm and cool white,
 * some curtained; offices: whole floors in fluorescent white). By day nothing
 * is drawn; the windows fade in as the sun goes down.
 */

/** Fraction of home windows lit, by local time (h, 0..24). */
const HOME_OCCUPANCY: [number, number][] = [
  [0, 0.22], [1, 0.14], [2, 0.09], [3, 0.07], [4, 0.06], [5, 0.09], [6, 0.22], [7, 0.3], [8, 0.18], [9, 0.12],
  [15, 0.14], [16, 0.28], [17, 0.42], [18, 0.56], [19, 0.63], [20, 0.65], [21, 0.62], [22, 0.52], [23, 0.36], [24, 0.22],
];
/** Fraction of office floors lit, by local time (h). */
const OFFICE_OCCUPANCY: [number, number][] = [
  [0, 0.06], [1, 0.04], [5, 0.04], [6, 0.08], [7, 0.25], [8, 0.6], [9, 0.8], [16, 0.8], [17, 0.78], [18, 0.64],
  [19, 0.5], [20, 0.37], [21, 0.25], [22, 0.15], [23, 0.09], [24, 0.06],
];

function curve(table: [number, number][], hours: number): number {
  const h = ((hours % 24) + 24) % 24;
  for (let i = 1; i < table.length; i++) {
    const [h1, v1] = table[i];
    if (h <= h1) {
      const [h0, v0] = table[i - 1];
      return v0 + ((v1 - v0) * (h - h0)) / (h1 - h0);
    }
  }
  return table[table.length - 1][1];
}

/** deterministic [0, 1) from an integer (lowbias32) */
function hash01(n: number): number {
  let x = n >>> 0;
  x ^= x >>> 16;
  x = Math.imul(x, 0x7feb352d);
  x ^= x >>> 15;
  x = Math.imul(x, 0x846ca68b);
  x ^= x >>> 16;
  return (x >>> 0) / 4294967296;
}

export const windowUniforms = {
  /** 0 by day, 1 at night (sun elevation +5 deg .. -5 deg) */
  uWinNight: { value: 0 },
  /** share of home windows lit */
  uWinHome: { value: 0.6 },
  /** share of office floors lit */
  uWinOffice: { value: 0.5 },
};

const WINDOW_GLSL = /* glsl */ `
  uniform float uWinNight;
  uniform float uWinHome;
  uniform float uWinOffice;
  varying vec2 vWall;        // metres along the wall, metres above the block base
  flat varying vec4 vWallInfo; // wall length, wall height, building seed, wall seed (flat: exact per wall)

  float winHash(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
  }

  // lit colour = lighting * (1 - dark glass) + window light
  vec3 buildingWindows(vec3 col) {
    vec2 fw = max(fwidth(vWall), vec2(1e-4)); // pixel footprint (m); before any branch
    float L = vWallInfo.x;
    float H = vWallInfo.y;
    if (uWinNight <= 0.0 || L < 1.0) return col;  // daylight, or roof
    float bs = vWallInfo.z * 977.0;
    float b1 = winHash(vec3(bs, 1.0, 7.0));
    float b2 = winHash(vec3(bs, 2.0, 3.0));
    float b3 = winHash(vec3(bs, 3.0, 5.0));
    float office = (H > 32.0 || (H > 16.0 && b1 < 0.55)) ? 1.0 : 0.0;

    // bays along the wall and floors from the base (0.3 m below ground) up to a 0.5 m parapet
    float nC = floor(L / mix(mix(3.0, 4.0, b2), 3.2, office) + 0.25);
    float usable = H - 0.8;
    float nF = floor(usable / mix(3.0, 3.9, office) + 0.35);
    if (nC < 1.0 || nF < 1.0 || usable < 2.2) return col;
    float cw = L / nC;
    float fh = usable / nF;
    float cx = vWall.x / cw;
    float fy = (vWall.y - 0.3) / fh;
    float ci = clamp(floor(cx), 0.0, nC - 1.0);
    float fi = floor(fy);
    float inRows = step(0.0, fy) * step(fy, nF);

    // window rectangle (m from the bay / floor centre); offices: ribbon windows
    float hx = cw * mix(mix(0.2, 0.33, b3), 0.44, office);
    float hy = fh * mix(0.25, 0.3, office);
    float yc = fh * mix(0.57, 0.58, office);
    float lx = (fract(cx) - 0.5) * cw;
    float ly = fract(fy) * fh - yc;
    float mx = clamp((hx - abs(lx)) / fw.x + 0.5, 0.0, 1.0);
    float my = clamp((hy - abs(ly)) / fw.y + 0.5, 0.0, 1.0);
    float glass = mx * my * inRows;

    // which windows are lit
    float wseed = vWallInfo.w * 613.0;
    float r1 = winHash(vec3(bs + wseed, ci, fi));
    float r2 = winHash(vec3(wseed, ci + 31.0, fi + 17.0));
    float r3 = winHash(vec3(bs, ci * 3.0 + 11.0, fi + wseed));
    float homeShare = uWinHome * mix(0.4, 1.45, b2) * step(0.09, b3); // some buildings stay dark
    float floorLit = step(winHash(vec3(bs, fi, 91.0)), uWinOffice * mix(0.6, 1.35, b2));
    float officeShare = floorLit * 0.9 + (1.0 - floorLit) * 0.04;
    float share = mix(homeShare, officeShare, office);
    float lit = step(r1, share);

    // colour: homes mix cool white (common in Japan) and warm light, some behind curtains
    vec3 cool = vec3(0.80, 0.87, 1.0);
    vec3 warm = mix(vec3(1.0, 0.62, 0.30), vec3(1.0, 0.47, 0.17), r3);
    vec3 home = r2 < 0.45 ? cool : warm;
    float curtain = step(0.7, r3);
    home = mix(home, home * vec3(1.0, 0.8, 0.55) * 0.42, curtain);
    vec3 fluor = vec3(0.84, 0.94, 1.0);
    vec3 light = mix(home * mix(0.8, 1.05, r2), fluor * 0.88, office);
    // ceiling light: a little brighter towards the top; a sash bar in wide home windows
    float grad = 0.82 + 0.3 * clamp(ly / hy * 0.5 + 0.5, 0.0, 1.0);
    float bar = (1.0 - office) * step(1.3, 2.0 * hx) * (1.0 - clamp((abs(lx) - 0.035) / fw.x + 0.5, 0.0, 1.0));
    vec3 sharp = light * grad * lit * glass * (1.0 - 0.75 * bar);

    // smaller on screen: first each window's light spread over its bay (the pattern of lit
    // windows stays), then, once bays are below a pixel, the average of the pattern (no shimmer).
    // Distant lights are lifted a little, as the eye sees point lights brighter than their area.
    float area = (2.0 * hx / cw) * (2.0 * hy / fh);
    float px = max(fw.x / cw, fw.y / fh);   // bay size in pixels, inverted
    float lod1 = smoothstep(0.25, 0.6, px);
    float lod2 = smoothstep(0.9, 2.2, px);
    vec3 avgLight = mix(mix(cool, vec3(1.0, 0.55, 0.24), 0.55) * 0.82, fluor * 0.88, office);
    vec3 cell = light * lit * area * inRows;
    vec3 avg = avgLight * share * area * inRows;
    vec3 emit = mix(sharp, mix(cell, avg, lod2) * mix(1.7, 1.15, office), lod1);
    float dark = mix(glass, area * inRows, lod1);
    return col * (1.0 - 0.45 * dark * uWinNight) + emit * uWinNight * 0.95;
  }
`;

/**
 * Wall-local coordinates for every vertex of a building mesh (see the header).
 * Roof vertices and anything not shaped like a wall quad get zeros (no windows).
 */
function addWallAttributes(mesh: THREE.Mesh, firstBuilding: number): number {
  const g = mesh.geometry;
  const pos = g.getAttribute('position').array as ArrayLike<number>; // quantised (x step)
  const nrm = g.getAttribute('normal')?.array as ArrayLike<number> | undefined;
  const step = mesh.scale.x;
  const n = pos.length / 3;
  const wall = new Float32Array(n * 4);
  const seed = new Float32Array(n * 2);
  let building = firstBuilding;
  let inRoof = true;
  let wallIdx = 0;
  if (nrm) {
    let i = 0;
    while (i < n) {
      if (Math.abs(nrm[i * 3 + 1]) > 64) {
        // roof
        inRoof = true;
        seed[i * 2] = hash01(building);
        i++;
        continue;
      }
      if (inRoof) {
        building++;
        wallIdx = 0;
        inRoof = false;
      }
      const a0 = i * 3, b0 = a0 + 3, b1 = a0 + 6, a1 = a0 + 9;
      const quad = i + 3 < n &&
        pos[a0] === pos[a1] && pos[a0 + 2] === pos[a1 + 2] &&
        pos[b0] === pos[b1] && pos[b0 + 2] === pos[b1 + 2] &&
        pos[a0 + 1] === pos[b0 + 1] && pos[a1 + 1] === pos[b1 + 1] && pos[a1 + 1] > pos[a0 + 1];
      if (!quad) {
        i++;
        continue;
      }
      const len = Math.hypot(pos[b0] - pos[a0], pos[b0 + 2] - pos[a0 + 2]) * step;
      const h = (pos[a1 + 1] - pos[a0 + 1]) * step;
      const sb = hash01(building);
      const sw = hash01(building * 977 + wallIdx++ + 0x5bd1e995);
      const uv = [[0, 0], [len, 0], [len, h], [0, h]];
      for (let k = 0; k < 4; k++) {
        const v = i + k;
        wall.set([uv[k][0], uv[k][1], len, h], v * 4);
        seed[v * 2] = sb;
        seed[v * 2 + 1] = sw;
      }
      i += 4;
    }
  }
  g.setAttribute('aWall', new THREE.BufferAttribute(wall, 4));
  g.setAttribute('aSeed', new THREE.BufferAttribute(seed, 2));
  return building;
}

export class BuildingLayer extends FeatureLayer {
  constructor(desc: BundleDesc | undefined) {
    super('buildings', desc, { color: 0xdedcd8 });
    const m = this.material;
    patchLambert(m); // terrain shadows + haze
    const env = m.onBeforeCompile;
    m.onBeforeCompile = (s, r) => {
      env(s, r);
      Object.assign(s.uniforms, windowUniforms);
      s.vertexShader = s.vertexShader
        .replace('#include <common>', '#include <common>\nattribute vec4 aWall;\nattribute vec2 aSeed;\nvarying vec2 vWall;\nflat varying vec4 vWallInfo;')
        .replace('#include <fog_vertex>', '#include <fog_vertex>\nvWall = aWall.xy;\nvWallInfo = vec4(aWall.zw, aSeed);');
      s.fragmentShader = s.fragmentShader
        .replace('#include <common>', `#include <common>\n${WINDOW_GLSL}`)
        .replace('gl_FragColor.rgb = applyAtmosphere(', 'gl_FragColor.rgb = buildingWindows( gl_FragColor.rgb );\ngl_FragColor.rgb = applyAtmosphere(');
    };
    m.customProgramCacheKey = () => 'buildings-windows';
    m.needsUpdate = true;
  }

  async load(onProgress?: (n: number) => void): Promise<void> {
    if (this.loaded) return;
    await super.load(onProgress);
    let b = 0;
    for (const m of this.group.children) b = addWallAttributes(m as THREE.Mesh, b);
  }

  /**
   * Windows for the sun elevation (deg) and local time (h). Daylight (or the
   * analysis modes' fixed light, light = false): no windows.
   */
  setTime(elevation: number, hours: number, light = true): void {
    const u = windowUniforms;
    u.uWinNight.value = light ? 1 - THREE.MathUtils.smoothstep(elevation, -5, 5) : 0;
    u.uWinHome.value = curve(HOME_OCCUPANCY, hours);
    u.uWinOffice.value = curve(OFFICE_OCCUPANCY, hours);
  }
}
