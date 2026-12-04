import * as THREE from 'three';
import { fetchBinary } from './assets';
import type { HeightField } from './collision';
import { ENV_GLSL, PHOTO_WHITE, envUniforms } from './environment';

/**
 * Trees of the 写実 map: one instanced card (2 triangles) per tree.
 *
 * Seen from the side the card stands upright and shows a trunk and a crown;
 * looking down it turns into a round crown facing the camera, so trees read
 * correctly from the ground and from the air.
 *  - broadleaf crowns are drawn as a cluster of foliage lobes (spheres packed in
 *    the crown, the front-most one wins), each lit on its own, with ragged
 *    leaf-cluster edges: the cauliflower look of real broadleaf crowns
 *  - conifers (スギ・モミ form) are narrow tiered cones whose drooping branch
 *    whorls are lit on top and shaded underneath
 *  - light: the current sun and sky, wrap-around + back-light through the
 *    leaves, terrain AND tree shadows (the shadow sweep runs over terrain +
 *    crown tops while the trees are shown), and canopy ambient occlusion:
 *    crowns low in a dense stand get less sky light
 *  - colour: the orthophoto colour of that tree (haze removed), varied per lobe
 *  - soft (anti-aliased) edges with alpha-to-coverage where MSAA is available
 *
 * The crowns are also rasterised into a canopy map (cover + crown-top height,
 * 2 m, heightmap grid) used for the forest floor under the trees (terrain.ts)
 * and into a surface model (ground + crown tops) for the shadow sweep.
 *
 * Distance LOD: inside a chunk the trees are stored in a height-weighted random
 * order, so drawing only the first part of a far chunk thins it out uniformly
 * (tall trees stay longest); the orthophoto on the terrain still shows the
 * canopy underneath.
 */
export interface VegetationDesc {
  file: string;
  count: number;
  bytes: number;
  layout: Record<string, [number, string, number]>;
  offset: [number, number, number];
  xz_step: number;
  y_step: number;
  h_step: number;
  r_step: number;
  chunks: [number, number][];
}

/** crown depth (m) of a tree of height h, crown radius r */
function crownDepth(h: number, r: number, conifer: boolean): number {
  return conifer ? h * 0.82 : Math.min(h * 0.7, Math.max(2 * r, h * 0.55));
}

/** Canopy map shared by the trees and the terrain (写実 map only). */
export const canopyUniforms = {
  uCanopy: { value: null as THREE.Texture | null },
  uCanopyRect: { value: new THREE.Vector4(0, 0, 1, 1) },
  uCanopyOn: { value: 0 },
  /** full tree density up to this distance (m), see Vegetation.update */
  uTreeLod: { value: 450 },
};

/** GLSL: canopy map lookup. r = crown cover 0..1, g = crown top above the ground (/64 m) */
export const CANOPY_GLSL = /* glsl */ `
  uniform sampler2D uCanopy;
  uniform vec4 uCanopyRect;
  uniform float uCanopyOn;
  uniform float uTreeLod;
  vec2 canopyAt(vec2 xz, float bias) {
    if (uCanopyOn < 0.5) return vec2(0.0);
    vec2 uv = (xz - uCanopyRect.xy) / uCanopyRect.zw;
    if (uv.x <= 0.0 || uv.y <= 0.0 || uv.x >= 1.0 || uv.y >= 1.0) return vec2(0.0);
    vec2 c = texture(uCanopy, uv, bias).rg;
    return vec2(c.r, c.g * 64.0);
  }
  // share of the trees drawn at this distance (matches Vegetation.update)
  float treeLodFade(float dist) { return clamp(uTreeLod * uTreeLod / max(dist * dist, 1.0), 0.0, 1.0); }
`;

const vertexShader = /* glsl */ `
  attribute vec3 iPos;      // trunk base (world)
  attribute vec2 iSize;     // height, crown radius (m)
  attribute vec3 iColor;    // photo colour (sRGB 0..1)
  attribute float iType;    // 0 broadleaf, 1 conifer
  uniform vec3 uPhotoHaze;  // orthophoto haze (linear), removed from the colour
  uniform vec3 uWhite;      // white balance of the photo colours
  varying vec2 vUv;
  varying vec3 vAlb;
  varying float vType;
  varying float vTop;
  varying float vCrown;     // crown depth / card height (side view)
  varying vec3 vWorld;
  varying vec3 vRight;
  varying vec3 vUp;
  varying vec3 vFwd;
  varying float vSeed;
  varying vec3 vSize;       // height, crown radius, crown depth (m)
  varying vec3 vCentre;     // crown centre (world)
  varying vec3 vBase;
  void main() {
    float h = iSize.x;
    float r = iSize.y;
    vec3 mid = iPos + vec3(0.0, h * 0.6, 0.0);
    vec3 toCam = normalize(cameraPosition - mid);
    float top = smoothstep(0.62, 0.93, toCam.y);              // 0: side view, 1: looking down
    vec3 camRight = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
    vec3 camUp = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
    vec3 hor = vec3(toCam.x, 0.0, toCam.z);
    vec3 cylRight = length(hor) > 1e-3 ? normalize(cross(vec3(0.0, 1.0, 0.0), hor)) : camRight;
    vec3 right = normalize(mix(cylRight, camRight, top));
    vec3 up = normalize(mix(vec3(0.0, 1.0, 0.0), camUp, top));
    float crownH = iType > 0.5 ? h * 0.82 : min(h * 0.7, max(2.0 * r, h * 0.55));
    float cardH = mix(h, 2.0 * r, top);
    vec3 centre = mix(iPos + vec3(0.0, h * 0.5, 0.0), iPos + vec3(0.0, h - crownH * 0.5, 0.0), top);
    vec3 wp = centre + right * (position.x * 2.0 * r) + up * ((position.y - 0.5) * cardH);
    vUv = vec2(position.x * 2.0, position.y);                  // x -1..1, y 0..1
    vSeed = fract(sin(dot(iPos.xz, vec2(12.9898, 78.233))) * 43758.5453);
    // albedo from the photo colour of the crown: haze removed and the photo's cool cast balanced;
    // a crown in shadow in the photo is lit by blue skylight only, so blue is kept below green
    // (true of all foliage); the brightness - the crown's average under its own self-shading,
    // sometimes in the shadow of a neighbour - is lifted into the range of foliage
    vec3 c = pow(iColor, vec3(2.2));
    c = max(c - uPhotoHaze, 0.0) / (1.0 - uPhotoHaze);
    c *= uWhite;
    c.b = min(c.b, c.g * (iType > 0.5 ? 0.78 : 0.72));
    c.r = max(c.r, c.g * 0.45);
    float l = max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 1e-4);
    c *= clamp(l * 1.6, iType > 0.5 ? 0.035 : 0.05, 0.2) / l;
    l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = max(mix(vec3(l), c, 1.2), 0.0);
    float s2 = fract(vSeed * 7.31);
    c *= mix(vec3(1.06, 1.04, 0.90), vec3(0.93, 0.99, 1.04), s2) * (0.9 + 0.2 * fract(vSeed * 3.17));
    vAlb = c;
    vType = iType;
    vTop = top;
    vCrown = crownH / h;
    vWorld = wp;
    vRight = right;
    vUp = up;
    vFwd = normalize(cross(right, up));
    vSize = vec3(h, r, crownH);
    vCentre = iPos + vec3(0.0, h - crownH * 0.5, 0.0);
    vBase = iPos;
    gl_Position = projectionMatrix * viewMatrix * vec4(wp, 1.0);
  }
`;

const fragmentShader = /* glsl */ `
  ${ENV_GLSL}
  ${CANOPY_GLSL}
  uniform float uPhotoNorm;
  uniform float uSunK;
  uniform float uAlphaCut;
  varying vec2 vUv;
  varying vec3 vAlb;
  varying float vType;
  varying float vTop;
  varying float vCrown;
  varying vec3 vWorld;
  varying vec3 vRight;
  varying vec3 vUp;
  varying vec3 vFwd;
  varying float vSeed;
  varying vec3 vSize;
  varying vec3 vCentre;
  varying vec3 vBase;

  float th(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float tn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(th(i), th(i + vec2(1, 0)), f.x), mix(th(i + vec2(0, 1)), th(i + vec2(1, 1)), f.x), f.y); }

  // foliage lobes of a broadleaf crown (unit crown): centre x, y, radius, depth of the centre
  const vec4 LOBES[8] = vec4[8](
    vec4(0.0, 0.12, 0.56, 0.0), vec4(0.42, 0.18, 0.42, 0.15), vec4(-0.44, 0.08, 0.44, -0.1),
    vec4(0.2, -0.38, 0.45, 0.2), vec4(-0.26, -0.4, 0.42, 0.05), vec4(0.04, 0.52, 0.4, 0.1),
    vec4(0.52, -0.2, 0.36, -0.2), vec4(-0.5, -0.14, 0.38, 0.25));

  void main() {
    float x = vUv.x;          // -1..1 across the crown
    float y = vUv.y;          // 0 (base) .. 1 (top) of the card
    float conifer = vType;
    float H = vSize.x;
    float R = vSize.y;
    // crown-local coordinates: side view = crown ellipse as the unit circle, top view = disc
    float cy = 1.0 - vCrown * 0.5;
    vec2 qs = vec2(x, (y - cy) / (vCrown * 0.5));
    vec2 qt = vec2(x, (y - 0.5) * 2.0);
    vec2 q = mix(qs, qt, vTop);
    // leaf clusters (~0.4 m) and twigs
    // foliage texture: clumps (1.2 m), leaf clusters (0.45 m), leaves (0.18 m); each octave
    // fades out before it gets finer than ~3 pixels (no stipple far away)
    vec2 lp = q * R + vSeed * 37.0;                                 // metres
    float mw = fwidth(lp.x) + fwidth(lp.y);                         // metres per pixel
    float f0 = 1.0 - smoothstep(0.3, 0.75, mw / 1.2);
    float c0 = tn(lp / 1.2);
    float leaf = 0.5 + (c0 - 0.5) * 0.55 * f0
                     + (tn(lp / 0.45 + 11.0) - 0.5) * 0.4 * (1.0 - smoothstep(0.4, 0.9, mw / 0.45))
                     + (tn(lp / 0.18 + 23.0) - 0.5) * 0.3 * (1.0 - smoothstep(0.4, 0.9, mw / 0.18));
    // clumps as bumps: lit on the sun side, shaded on the other
    vec2 bump = vec2(tn((lp + vec2(0.3, 0.0)) / 1.2) - c0, tn((lp + vec2(0.0, 0.3)) / 1.2) - c0) * f0 * 3.2;
    float qw = max(fwidth(q.x) + fwidth(q.y), 1e-4);                // crown units per pixel

    // ---- trunk (side views only), tapered, below / into the crown
    float tw = clamp((0.1 + 0.017 * H) / R, 0.025, 0.13);
    float trunkTop = conifer > 0.5 ? 0.9 : 1.0 - vCrown * 0.5;
    float trunkD = max(abs(x) - tw * (1.0 - 0.35 * y), y - trunkTop) * mix(1.0, 1e3, step(0.5, vTop));
    float trunkFw = max(fwidth(trunkD), 1e-4);                      // (derivatives before any discard)
    if (trunkD > 0.05 && dot(q, q) > 1.3 && (conifer < 0.5 || vTop > 0.5)) discard;   // outside: skip the work

    vec3 nl;            // crown-local normal (x right, y up, z towards the camera)
    float field;        // signed distance to the crown outline (crown units, < 0 inside)
    float ao;           // self occlusion
    float depth;        // how far the visible surface lies towards the camera (-1..1 crown radii)
    float tint;
    if (conifer < 0.5) {
      // ---- broadleaf: union of foliage lobes; the front-most lobe is the visible one
      field = 1e3;
      float best = -2.0;
      vec3 nb = vec3(0.0, 0.0, 1.0);
      float id = 0.0;
      float edge = (leaf - 0.5) * 0.5;
      // lobe layout: a template, mirrored / turned / resized per tree
      float mir = fract(vSeed * 3.71) < 0.5 ? -1.0 : 1.0;
      float rot = (fract(vSeed * 5.13) - 0.5) * 0.9;
      mat2 rm = mat2(cos(rot), sin(rot), -sin(rot), cos(rot));
      for (int i = 0; i < 8; i++) {
        float fi = float(i);
        vec4 L = LOBES[i];
        vec2 c = rm * vec2(L.x * mir, L.y);
        float rho = L.z * (0.88 + 0.24 * fract(vSeed * (fi * 7.13 + 3.1)));
        c *= min(1.0, (0.96 - rho) / max(length(c), 1e-3));      // stay inside the crown
        float zc = L.w;
        float d = length(q - c) / rho;
        d += edge * smoothstep(0.55, 1.0, d);                    // ragged leaf-cluster edges
        field = min(field, (d - 1.0) * rho);
        if (d < 1.0) {
          float zz = sqrt(1.0 - d * d);
          float z = zc + rho * zz;
          if (z > best) { best = z; nb = vec3((q - c) / rho, zz); id = fi; }
        }
      }
      vec3 nc = vec3(q, sqrt(max(1.0 - dot(q, q), 0.0)));       // the crown as a whole
      nl = normalize(mix(nc, nb, 0.7) + vec3(-bump, 0.15));
      depth = best;
      // crevices between lobes and the deep inside of the crown are darker
      ao = mix(0.5, 1.0, smoothstep(-0.35, 0.55, best)) * mix(0.72, 1.0, nb.z);
      tint = fract(sin(id * 5.1 + vSeed * 23.0) * 43758.5453);
    } else {
      // ---- conifer: tiered cone (side) / star-shaped crown (top)
      float t = clamp((y - (1.0 - vCrown)) / vCrown, 0.0, 1.0);   // 0 crown base .. 1 tip
      float tiers = max(4.0, floor(H * vCrown / (0.9 + 0.7 * fract(vSeed * 5.3))));
      float u = fract(t * tiers + vSeed + 0.18 * sin(x * 5.0 + vSeed * 20.0));   // whorls droop unevenly
      float w = pow(1.0 - t, 0.85) * (0.76 + 0.24 * pow(1.0 - u, 0.8)) * 0.97;
      w *= 1.0 + (tn(vec2(y * H * 1.7, vSeed * 40.0 + sign(x))) - 0.5) * 0.4 + (leaf - 0.5) * 0.5;   // branch sprays
      float sideD = max(abs(x) - w, (1.0 - vCrown) - y);
      float xn = clamp(x / max(w, 0.04), -1.0, 1.0);
      vec3 ns = vec3(xn * 0.85, 0.4 + 0.3 * (1.0 - u), sqrt(max(1.0 - xn * xn, 0.0)));
      float aoS = 1.0 - 0.32 * smoothstep(0.5, 1.0, u);           // under the skirt of the next whorl
      float rr = length(qt);
      float a = atan(qt.y, qt.x);
      float star = 0.82 + 0.12 * cos(a * 7.0 + vSeed * 6.0) + (leaf - 0.5) * 0.3;
      float topD = rr - star;
      vec3 nt = vec3(qt * 0.8, sqrt(max(1.0 - rr * rr * 0.64, 0.0)));
      float aoT = mix(0.65, 1.0, smoothstep(0.9, 0.2, rr) * 0.5 + 0.5 * smoothstep(0.3, 0.7, leaf));
      field = mix(sideD, topD, vTop);
      nl = normalize(mix(ns, nt, vTop) + vec3(-bump * 0.6, 0.0));
      ao = mix(aoS, aoT, vTop);
      depth = nl.z * 0.6;
      tint = fract(sin(floor(t * tiers) * 91.3 + vSeed * 31.0) * 43758.5453);
    }
    // anti-aliased outline (alpha-to-coverage with MSAA, alpha test otherwise)
    float aCrown = clamp(0.5 - field / qw, 0.0, 1.0);
    float aTrunk = clamp(0.5 - trunkD / trunkFw, 0.0, 1.0);
    float alpha = max(aCrown, aTrunk);
    if (alpha < uAlphaCut) discard;
    bool crown = aCrown >= aTrunk || field < 0.0;

    vec3 col;
    if (crown) {
      vec3 n = normalize(vRight * nl.x + vUp * nl.y + vFwd * nl.z);
      // a point on the 3D crown surface (for the shadow lookup): out along the normal, past the own crown
      vec3 p3 = vCentre + n * vec3(R, vSize.z * 0.5, R) + n * 1.2;
      float sh = sunShadow(p3) * sunShadow(vWorld + n * 0.5 + vec3(0.0, 0.5, 0.0));
      // canopy ambient occlusion: low in a dense stand there is little sky
      vec2 cn = canopyAt(vBase.xz, 2.5);
      float rel = (p3.y - vBase.y) / max(cn.y, 3.0);
      float canopyAo = 1.0 - 0.6 * cn.x * (1.0 - smoothstep(0.45, 1.05, rel));
      vec3 V = normalize(cameraPosition - vWorld);
      float ndl = dot(n, uSunDir);
      float wrap = max((ndl + 0.3) / 1.3, 0.0);                 // light scattered inside the foliage
      float back = pow(max(dot(-V, uSunDir), 0.0), 4.0) * (1.0 - 0.6 * nl.z) * 0.55;   // back-lit leaves glow
      vec3 alb = vAlb * mix(vec3(1.07, 1.05, 0.88), vec3(0.9, 0.98, 1.07), tint);
      alb *= 0.6 + 0.8 * leaf;                                   // clumps lit, gaps between them dark
      alb = mix(alb, alb * vec3(1.08, 1.06, 0.86), smoothstep(0.2, 0.9, ndl) * 0.5);   // sunlit leaves warmer
      vec3 sun = uSunColor * uSunI * uSunK * (wrap * sh + back * mix(0.35, 1.0, sh));
      vec3 sky = mix(uAmbGround, uAmbSky, n.y * 0.5 + 0.5) * ao * canopyAo;
      col = alb * (sky + sun * mix(0.75, 1.0, ao)) / uPhotoNorm;
      col += uSunColor * uSunI * uSunK * sh * pow(max(dot(reflect(-uSunDir, n), V), 0.0), 18.0) * 0.035 * leaf;   // leaf sheen
    } else {
      // bark: grey-brown, cylindrical shading, vertical fissures
      float xt = clamp(x / (tw * (1.0 - 0.35 * y)), -1.0, 1.0);
      vec3 n = normalize(vRight * xt + vFwd * sqrt(max(1.0 - xt * xt, 0.0)));
      float fiss = tn(vec2(xt * 3.0 + vSeed * 9.0, y * H * 1.6));
      vec3 bark = vec3(0.085, 0.072, 0.06) * (0.75 + 0.5 * fiss) * mix(1.0, 1.25, conifer);
      float sh = sunShadow(vWorld + n * 0.3);
      vec2 cn = canopyAt(vBase.xz, 2.5);
      vec3 sky = mix(uAmbGround, uAmbSky, 0.6) * (1.0 - 0.6 * cn.x);
      col = bark * (sky + uSunColor * uSunI * uSunK * max(dot(n, uSunDir), 0.0) * sh) / uPhotoNorm;
    }
    gl_FragColor = vec4(envSoftClip(applyAtmosphere(col, vWorld)), alpha);
    #include <colorspace_fragment>
  }
`;

export class Vegetation {
  readonly group = new THREE.Group();
  readonly material: THREE.ShaderMaterial;
  loaded = false;
  count = 0;
  /** full density up to this distance (m); beyond it density falls as (near/d)^2 */
  lodNear = 450;
  lodMin = 0.12;
  /** ground + crown tops on the heightmap grid (for the shadow sweep) */
  surface: Float32Array | null = null;
  canopy: THREE.DataTexture | null = null;
  private loading: Promise<void> | null = null;
  private chunks: { geo: THREE.InstancedBufferGeometry; n: number; box: THREE.Box3 }[] = [];

  constructor(
    readonly desc: VegetationDesc | undefined,
    photoNorm: number,
    sunK: number,
    readonly hf: HeightField,
    haze: THREE.Vector3,
    msaa: boolean,
  ) {
    this.group.name = 'vegetation';
    this.group.visible = false;
    canopyUniforms.uTreeLod.value = this.lodNear;
    this.material = new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: {
        ...envUniforms,
        ...canopyUniforms,
        uPhotoNorm: { value: photoNorm },
        uSunK: { value: sunK },
        uPhotoHaze: { value: haze },
        uWhite: { value: PHOTO_WHITE },
        uAlphaCut: { value: msaa ? 0.02 : 0.5 },
      },
      alphaToCoverage: msaa,
    });
  }

  /** load at start-up when the 写実 map is the initial mode, else on first use (only the 写実 map needs it) */
  load(onProgress?: (n: number) => void): Promise<void> {
    if (!this.desc) return Promise.resolve();
    if (!this.loading) this.loading = this.doLoad(this.desc, onProgress);
    return this.loading;
  }

  private async doLoad(d: VegetationDesc, onProgress?: (n: number) => void): Promise<void> {
    const buf = await fetchBinary(d.file, onProgress);
    const L = d.layout;
    const arr = <T>(k: string, C: new (b: ArrayBuffer, o: number, n: number) => T) => new C(buf, L[k][0], L[k][2]);
    const xs = arr('x', Uint16Array);
    const zs = arr('z', Uint16Array);
    const ys = arr('y', Uint16Array);
    const hs = arr('h', Uint8Array);
    const rs = arr('r', Uint8Array);
    const rgb = arr('rgb', Uint8Array);
    const type = arr('type', Uint8Array);
    const [ox, oy, oz] = d.offset;
    // one unit quad: x -0.5..0.5, y 0..1
    const quad = new Float32Array([-0.5, 0, 0, 0.5, 0, 0, 0.5, 1, 0, -0.5, 1, 0]);
    for (const [start, n] of d.chunks) {
      const g = new THREE.InstancedBufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(quad, 3));
      g.setIndex([0, 1, 2, 0, 2, 3]);
      const pos = new Float32Array(n * 3);
      const size = new Float32Array(n * 2);
      const col = new Uint8Array(n * 3);
      const typ = new Float32Array(n);
      const box = new THREE.Box3();
      const v = new THREE.Vector3();
      for (let i = 0; i < n; i++) {
        const k = start + i;
        pos[i * 3] = ox + xs[k] * d.xz_step;
        pos[i * 3 + 1] = oy + ys[k] * d.y_step;
        pos[i * 3 + 2] = oz + zs[k] * d.xz_step;
        size[i * 2] = hs[k] * d.h_step;
        size[i * 2 + 1] = rs[k] * d.r_step;
        col.set(rgb.subarray(k * 3, k * 3 + 3), i * 3);
        typ[i] = type[k];
        box.expandByPoint(v.set(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]));
        box.expandByPoint(v.set(pos[i * 3], pos[i * 3 + 1] + size[i * 2] + 1, pos[i * 3 + 2]));
      }
      box.expandByScalar(7);
      g.setAttribute('iPos', new THREE.InstancedBufferAttribute(pos, 3));
      g.setAttribute('iSize', new THREE.InstancedBufferAttribute(size, 2));
      g.setAttribute('iColor', new THREE.InstancedBufferAttribute(col, 3, true));
      g.setAttribute('iType', new THREE.InstancedBufferAttribute(typ, 1));
      g.instanceCount = n;
      g.boundingBox = box;
      g.boundingSphere = box.getBoundingSphere(new THREE.Sphere());
      const m = new THREE.Mesh(g, this.material);
      m.frustumCulled = true;
      m.name = 'trees';
      this.group.add(m);
      this.chunks.push({ geo: g, n, box });
      this.count += n;
    }
    this.buildCanopy(d, xs, zs, ys, hs, rs, type);
    this.loaded = true;
  }

  /**
   * Rasterise the crowns on the heightmap grid (2 m): crown cover (soft disc)
   * and crown-top height above the ground -> canopy texture; ground + crown top
   * (a dome per crown) -> surface model for the shadow sweep.
   */
  private buildCanopy(d: VegetationDesc, xs: Uint16Array, zs: Uint16Array, ys: Uint16Array, hs: Uint8Array, rs: Uint8Array, type: Uint8Array): void {
    const { nx, nz, res, x0, z0 } = this.hf;
    const ground = this.hf.heights;
    const cover = new Float32Array(nx * nz);
    const surf = Float32Array.from(ground);
    const [ox, oy, oz] = d.offset;
    for (let k = 0; k < d.count; k++) {
      const x = ox + xs[k] * d.xz_step;
      const z = oz + zs[k] * d.xz_step;
      const y = oy + ys[k] * d.y_step;
      const h = hs[k] * d.h_step;
      const r = rs[k] * d.r_step;
      const con = type[k] === 1;
      const ch = crownDepth(h, r, con);
      const ci = (x - x0) / res;
      const cj = (z - z0) / res;
      const ri = (r + 1) / res;
      for (let j = Math.max(0, Math.floor(cj - ri)); j <= Math.min(nz - 1, Math.ceil(cj + ri)); j++) {
        for (let i = Math.max(0, Math.floor(ci - ri)); i <= Math.min(nx - 1, Math.ceil(ci + ri)); i++) {
          const dd = Math.hypot((i - ci) * res, (j - cj) * res) / r;
          if (dd >= 1.15) continue;
          const idx = j * nx + i;
          // soft-edged disc; a crown passes some light (gaps between leaf clusters)
          const a = 0.88 * Math.min(1, Math.max(0, (1.15 - dd) / 0.35));
          cover[idx] = 1 - (1 - cover[idx]) * (1 - a);
          if (dd < 1) {
            const top = con ? y + h - ch * dd * 0.9 : y + h - ch * 0.5 * (1 - Math.sqrt(1 - dd * dd));
            if (top > surf[idx]) surf[idx] = top;
          }
        }
      }
    }
    const tex = new Uint8Array(nx * nz * 2);
    for (let idx = 0; idx < nx * nz; idx++) {
      tex[idx * 2] = Math.round(Math.min(1, cover[idx]) * 255);
      tex[idx * 2 + 1] = Math.round(Math.min(255, Math.max(0, ((surf[idx] - ground[idx]) / 64) * 255)));
    }
    const t = new THREE.DataTexture(tex, nx, nz, THREE.RGFormat, THREE.UnsignedByteType);
    t.flipY = false;
    t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
    t.magFilter = THREE.LinearFilter;
    t.minFilter = THREE.LinearMipmapLinearFilter;
    t.generateMipmaps = true;
    t.needsUpdate = true;
    this.canopy = t;
    this.surface = surf;
    canopyUniforms.uCanopy.value = t;
    canopyUniforms.uCanopyRect.value.set(x0 - res / 2, z0 - res / 2, nx * res, nz * res);
  }

  /** distance LOD (per chunk); call once per frame while visible */
  update(camera: THREE.Camera): void {
    if (!this.group.visible) return;
    const p = camera.position;
    for (const c of this.chunks) {
      const d = c.box.distanceToPoint(p);
      const f = d <= this.lodNear ? 1 : Math.max(this.lodMin, (this.lodNear / d) ** 2);
      c.geo.instanceCount = Math.ceil(c.n * f);
    }
  }

  /** instances drawn with the current LOD (before frustum culling) */
  get drawn(): number {
    return this.chunks.reduce((a, c) => a + c.geo.instanceCount, 0);
  }

  set visible(v: boolean) {
    this.group.visible = v;
    canopyUniforms.uCanopyOn.value = v && this.canopy ? 1 : 0;
  }

  get visible(): boolean {
    return this.group.visible;
  }
}
