import * as THREE from 'three';
import type { HeightField } from './collision';
import { solarPosition, sunDirection, sunlight } from './sun';

/**
 * Time of day: the real sun for Sendai on a given date and time drives
 *  - an analytic sky dome with the sun disc, its glow and dusk colours
 *  - the sun light (direction, colour after atmospheric extinction) and the
 *    sky (ambient) light used by every material
 *  - aerial perspective (haze that turns warm towards the sun)
 *  - terrain shadows: a "shadow height" field swept over the 2 m heightmap
 *    whenever the sun moves (no shadow maps, one texture lookup per pixel).
 * Ideas follow Gerupamasini/shrine (engine/sun.ts, sky.ts, atmosphere.ts),
 * reduced to what a lightweight viewer needs.
 */

/** Irradiance of the noon sun on a surface facing it, in the terrain shader's units. */
export const SUN_K = 0.88;
/**
 * Irradiance on flat ground under which the orthophoto was taken (autumn,
 * late morning): sky 0.42 + sun 0.88 x sin(38 deg). Photo colours are divided
 * by it, so the photo is reproduced unchanged under the same light.
 */
export const PHOTO_NORM = 0.42 + SUN_K * 0.616;
/**
 * Haze (airlight) in the orthophoto, linear: its darkest pixels are about sRGB
 * (21, 38, 39), a blue-green veil rather than black shadow. The 写実 map removes
 * 70 % of it (the viewer adds its own aerial perspective).
 */
export const PHOTO_HAZE = new THREE.Vector3(0.0075, 0.0194, 0.0203).multiplyScalar(0.7);
/** 写実 map: white balance for the photo's cool cast (paving and roofs read blue-grey) */
export const PHOTO_WHITE = new THREE.Vector3(1.04, 1.0, 0.95);

export const envUniforms = {
  uSunDir: { value: new THREE.Vector3(0.27, 0.62, 0.74).normalize() },
  uSunColor: { value: new THREE.Color(1, 1, 1) },
  uSunI: { value: 1 },
  uAmbSky: { value: new THREE.Vector3(0.42, 0.43, 0.45) },
  uAmbGround: { value: new THREE.Vector3(0.13, 0.13, 0.12) },
  uDay: { value: 1 },
  uDusk: { value: 0 },
  uFogAmb: { value: new THREE.Color(0.62, 0.7, 0.8) },
  uFogSun: { value: new THREE.Color(0.3, 0.27, 0.22) },
  uHaze: { value: 0.00006 },
  uFogNear: { value: 2200 },
  uFogFar: { value: 4000 },
  uShadowTex: { value: null as THREE.Texture | null },
  uShadowRect: { value: new THREE.Vector4(0, 0, 1, 1) },
  uShadowOn: { value: 1 },
  uTime: { value: 0 },
};

/** GLSL: uniforms + sky radiance, aerial perspective and terrain shadow. */
export const ENV_GLSL = /* glsl */ `
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform float uSunI;
  uniform vec3 uAmbSky;
  uniform vec3 uAmbGround;
  uniform float uDay;
  uniform float uDusk;
  uniform vec3 uFogAmb;
  uniform vec3 uFogSun;
  uniform float uHaze;
  uniform float uFogNear;
  uniform float uFogFar;
  uniform sampler2D uShadowTex;
  uniform vec4 uShadowRect;
  uniform float uShadowOn;
  uniform float uTime;

  float envHG(float mu, float g) { return (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * mu, 1.5) * 0.0796; }

  // clear-sky radiance (linear) for a view direction
  vec3 skyRadiance(vec3 d) {
    float h = d.y;
    float mu = dot(d, uSunDir);
    vec3 zenDay = vec3(0.13, 0.27, 0.62);
    vec3 horDay = vec3(0.56, 0.67, 0.80);
    vec3 zenNight = vec3(0.004, 0.006, 0.016);
    vec3 horNight = vec3(0.012, 0.016, 0.032);
    float t = pow(clamp(h, 0.0, 1.0), 0.42);
    vec3 col = mix(mix(horNight, horDay, uDay), mix(zenNight, zenDay, uDay), t);
    // twilight: deep blue zenith, warm band on the sun side, pink-violet band opposite (belt of Venus)
    vec3 hs = normalize(vec3(uSunDir.x, 0.0, uSunDir.z) + 1e-5);
    float side = dot(normalize(vec3(d.x, 0.0, d.z) + 1e-5), hs) * 0.5 + 0.5;
    float band = exp(-max(h, 0.0) * 5.5);
    vec3 warm = mix(vec3(0.95, 0.52, 0.24), vec3(1.0, 0.30, 0.08), uDusk);
    vec3 cool = vec3(0.30, 0.22, 0.34);
    vec3 dusk = mix(cool * (0.4 + 0.6 * uDay), warm * (0.35 + 0.9 * uDay), pow(side, 2.2));
    col = mix(col, dusk, band * uDusk * 0.85);
    col = mix(col, col * vec3(0.55, 0.6, 1.05), uDusk * (1.0 - band) * 0.35);
    // forward scattering around the sun: broad haze glow + tight glare (sqrt: stays visible at low sun)
    float sI = sqrt(uSunI);
    col += uSunColor * uSunI * (envHG(mu, 0.76) * 0.42 + envHG(mu, 0.2) * 0.05);
    col += uSunColor * sI * (envHG(mu, 0.97) * 0.010 + envHG(mu, 0.9) * mix(0.04, 0.015, uDay - uDusk * 0.5)) * smoothstep(-0.03, 0.02, uSunDir.y);
    // low sun: the horizon on the sun side glows in the colour of the reddened beam
    col += uSunColor * uDusk * sI * band * pow(side, 6.0) * 0.55;
    return col;
  }

  vec3 envSoftClip(vec3 c) {
    return mix(c, 0.82 + 0.18 * (1.0 - exp(-(c - 0.82) / 0.18)), step(vec3(0.82), c));
  }

  // fraction of direct sun reaching a world point (1 = lit)
  float sunShadow(vec3 p) {
    if (uShadowOn < 0.5) return 1.0;
    vec2 uv = (p.xz - uShadowRect.xy) / uShadowRect.zw;
    if (uv.x <= 0.0 || uv.y <= 0.0 || uv.x >= 1.0 || uv.y >= 1.0) return 1.0;
    float s = texture2D(uShadowTex, uv).r;      // height of the shadow boundary (m)
    return clamp((p.y + 0.6 - s) / 1.6 + 0.5, 0.0, 1.0);
  }

  // haze + draw-distance fade; in-scattered light turns warm towards the sun
  vec3 applyAtmosphere(vec3 col, vec3 wp) {
    vec3 ray = wp - cameraPosition;
    float dist = length(ray);
    vec3 dir = ray / max(dist, 1e-4);
    float sunAmt = clamp(envHG(dot(dir, uSunDir), 0.7) * 1.4, 0.0, 1.0) * smoothstep(-0.08, 0.05, uSunDir.y);
    vec3 inscatter = uFogAmb + uFogSun * sunAmt;
    float a = 1.0 - exp(-dist * uHaze);
    a = max(a, smoothstep(uFogNear, uFogFar, dist));
    return mix(col, inscatter, a);
  }
`;

const skyVertex = /* glsl */ `
  varying vec3 vDir;
  void main() {
    vDir = position;
    vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_Position = vec4(p.xy, p.w * 0.99999, p.w);
  }
`;

const skyFragment = /* glsl */ `
  ${ENV_GLSL}
  varying vec3 vDir;
  void main() {
    vec3 d = normalize(vDir);
    vec3 col = skyRadiance(vec3(d.x, max(d.y, 0.0), d.z));
    // below the horizon: the same haze colour the terrain fades into
    float sunAmt = clamp(envHG(dot(d, uSunDir), 0.7) * 1.4, 0.0, 1.0) * smoothstep(-0.08, 0.05, uSunDir.y);
    vec3 haze = uFogAmb + uFogSun * sunAmt;
    col = mix(col, haze, smoothstep(0.02, -0.03, d.y) * 0.9 + exp(-max(d.y, 0.0) * 40.0) * 0.25);
    // sun disc (0.53 deg), limb-darkened, brightness normalised so its colour survives the clip
    float mu = dot(d, uSunDir);
    float r = acos(clamp(mu, -1.0, 1.0));
    float rad = radians(0.27);
    float disc = 1.0 - smoothstep(rad * 0.92, rad * 1.08, r);
    float limb = 0.75 + 0.25 * sqrt(max(1.0 - (r / rad) * (r / rad), 0.0));
    col += uSunColor * disc * limb * 1.35 * smoothstep(0.0, 0.04, uSunI + 0.02) * step(-0.01, d.y);
    col = envSoftClip(col);
    gl_FragColor = vec4(col, 1.0);
    #include <colorspace_fragment>
  }
`;

export interface EnvState {
  date: string;
  hours: number;
  azimuth: number;
  elevation: number;
}

export class Environment {
  readonly sky: THREE.Mesh;
  readonly state: EnvState = { date: '', hours: 0, azimuth: 0, elevation: 0 };
  private shadowTex: THREE.DataTexture;
  private shadowData: Float32Array;
  private lastShadowSun = new THREE.Vector3();
  private shadowsEnabled = true;
  /** surface swept for shadows: the ground, or ground + crown tops while the trees are shown */
  private surface: Float32Array;

  constructor(
    readonly hf: HeightField,
    readonly hemi: THREE.HemisphereLight,
    readonly sun: THREE.DirectionalLight,
    renderer: THREE.WebGLRenderer,
  ) {
    this.surface = hf.heights;
    const mat = new THREE.ShaderMaterial({
      uniforms: envUniforms,
      vertexShader: skyVertex,
      fragmentShader: skyFragment,
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: false,
    });
    this.sky = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 24), mat);
    this.sky.scale.setScalar(1000);
    this.sky.frustumCulled = false;
    this.sky.renderOrder = -1000;
    this.sky.name = 'sky';

    // shadow-height texture on the heightmap grid (texel centres = heightmap nodes)
    this.shadowData = new Float32Array(hf.nx * hf.nz).fill(-1e4);
    this.shadowTex = new THREE.DataTexture(this.shadowData, hf.nx, hf.nz, THREE.RedFormat, THREE.FloatType);
    const linear = renderer.extensions.has('OES_texture_float_linear');
    this.shadowTex.magFilter = this.shadowTex.minFilter = linear ? THREE.LinearFilter : THREE.NearestFilter;
    this.shadowTex.wrapS = this.shadowTex.wrapT = THREE.ClampToEdgeWrapping;
    this.shadowTex.flipY = false;
    this.shadowTex.generateMipmaps = false;
    this.shadowTex.needsUpdate = true;
    envUniforms.uShadowTex.value = this.shadowTex;
    envUniforms.uShadowRect.value.set(hf.x0 - hf.res / 2, hf.z0 - hf.res / 2, hf.nx * hf.res, hf.nz * hf.res);
  }

  setShadows(on: boolean): void {
    this.shadowsEnabled = on;
    envUniforms.uShadowOn.value = on ? 1 : 0;
    if (on) this.updateShadows(true);
  }

  /** Shadow-casting surface on the heightmap grid (null: the ground). Trees pass ground + crown tops. */
  setShadowSurface(surface: Float32Array | null): void {
    const s = surface ?? this.hf.heights;
    if (s === this.surface) return;
    this.surface = s;
    this.updateShadows(true);
  }

  /** Set date ('YYYY-MM-DD') and local time (h); recompute sun, sky, lights, shadows. */
  set(date: string, hours: number): void {
    const p = solarPosition(date, hours);
    Object.assign(this.state, { date, hours, azimuth: p.azimuth, elevation: p.elevation });
    const u = envUniforms;
    const el = p.elevation;
    sunDirection(p.azimuth, el, u.uSunDir.value);
    const s = sunlight(el);
    u.uSunColor.value.copy(s.color);
    u.uSunI.value = s.intensity;
    const day = THREE.MathUtils.smoothstep(el, -10, 10);
    const dusk = THREE.MathUtils.smoothstep(el, -9, -1) * (1 - THREE.MathUtils.smoothstep(el, 3, 16));
    u.uDay.value = day;
    u.uDusk.value = dusk;
    // sky light: blue-grey by day, warmer and dimmer around sunset, deep blue at night
    const ambDay = new THREE.Vector3(0.42, 0.43, 0.45);
    const ambDusk = new THREE.Vector3(0.24, 0.2, 0.23);
    const ambNight = new THREE.Vector3(0.018, 0.022, 0.04);
    const a = ambDusk.clone().lerp(ambDay, THREE.MathUtils.smoothstep(el, 3, 25));
    a.lerp(ambNight, 1 - THREE.MathUtils.smoothstep(el, -9, 1));
    u.uAmbSky.value.copy(a);
    u.uAmbGround.value.copy(a).multiplyScalar(0.31);
    // haze: horizon sky colour away from the sun; warm in-scatter towards it
    const hor = new THREE.Color(0.56, 0.67, 0.8).lerp(new THREE.Color(0.012, 0.016, 0.032), 1 - day);
    hor.lerp(new THREE.Color(0.3, 0.26, 0.32), dusk * 0.6);
    u.uFogAmb.value.copy(hor).multiplyScalar(0.9);
    u.uFogSun.value.copy(s.color).multiplyScalar(0.55 * s.intensity);
    u.uHaze.value = THREE.MathUtils.lerp(0.00006, 0.00009, dusk);
    // built-in (Lambert) materials: same light, in three.js units (x PI)
    this.sun.position.copy(u.uSunDir.value).multiplyScalar(1000);
    this.sun.color.copy(s.color);
    this.sun.intensity = SUN_K * s.intensity * Math.PI;
    const m = Math.max(a.x, a.y, a.z, 1e-4);
    this.hemi.color.setRGB(a.x / m, a.y / m, a.z / m);
    this.hemi.groundColor.setRGB((a.x / m) * 0.31, (a.y / m) * 0.31, (a.z / m) * 0.31);
    this.hemi.intensity = m * Math.PI;
    this.updateShadows(false);
  }

  /**
   * Shadow heights by a sweep along the sun's azimuth: S(cell) = max(H, S) of the
   * neighbour towards the sun minus the drop of the sun ray over one step. A point
   * (x, y, z) is in shadow when y < S(x, z). O(N) per sun position.
   */
  private updateShadows(force: boolean): void {
    if (!this.shadowsEnabled) return;
    const L = envUniforms.uSunDir.value;
    if (!force && L.distanceTo(this.lastShadowSun) < 1e-4) return;
    this.lastShadowSun.copy(L);
    const { nx, nz, res } = this.hf;
    const H = this.surface;
    const S = this.shadowData;
    S.fill(-1e4);
    const lh = Math.hypot(L.x, L.z);
    if (L.y > 0 && lh > 1e-4) {
      const tanEl = L.y / lh;
      const dx = L.x / lh;
      const dz = L.z / lh;
      if (Math.abs(dx) >= Math.abs(dz)) {
        const sx = Math.sign(dx);
        const di = dz / Math.abs(dx);
        const drop = res * Math.hypot(1, di) * tanEl;
        for (let j = sx > 0 ? nx - 2 : 1; sx > 0 ? j >= 0 : j < nx; j -= sx) {
          const jp = j + sx;
          for (let i = 0; i < nz; i++) {
            const fi = i + di;
            const i0 = Math.floor(fi);
            if (i0 < 0 || i0 + 1 >= nz) continue;
            const t = fi - i0;
            const k0 = i0 * nx + jp;
            const k1 = k0 + nx;
            const o0 = H[k0] > S[k0] ? H[k0] : S[k0];
            const o1 = H[k1] > S[k1] ? H[k1] : S[k1];
            S[i * nx + j] = o0 + (o1 - o0) * t - drop;
          }
        }
      } else {
        const sz = Math.sign(dz);
        const dj = dx / Math.abs(dz);
        const drop = res * Math.hypot(1, dj) * tanEl;
        for (let i = sz > 0 ? nz - 2 : 1; sz > 0 ? i >= 0 : i < nz; i -= sz) {
          const ip = i + sz;
          for (let j = 0; j < nx; j++) {
            const fj = j + dj;
            const j0 = Math.floor(fj);
            if (j0 < 0 || j0 + 1 >= nx) continue;
            const t = fj - j0;
            const k0 = ip * nx + j0;
            const k1 = k0 + 1;
            const o0 = H[k0] > S[k0] ? H[k0] : S[k0];
            const o1 = H[k1] > S[k1] ? H[k1] : S[k1];
            S[i * nx + j] = o0 + (o1 - o0) * t - drop;
          }
        }
      }
    }
    this.shadowTex.needsUpdate = true;
  }

  update(camera: THREE.Camera, dt: number): void {
    this.sky.position.copy(camera.position);
    this.sky.updateMatrix();
    this.sky.updateMatrixWorld();
    envUniforms.uTime.value += dt;
  }
}

/**
 * Give a built-in (Lambert) material the shared environment: terrain shadows on
 * the direct sun light and the same aerial perspective as the terrain.
 */
export function patchLambert(m: THREE.MeshLambertMaterial): void {
  m.fog = false;
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, envUniforms);
    s.vertexShader = s.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vEnvWorld;')
      .replace('#include <fog_vertex>', '#include <fog_vertex>\nvEnvWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    const lights = THREE.ShaderChunk.lights_fragment_begin.replace(
      'getDirectionalLightInfo( directionalLight, directLight );',
      'getDirectionalLightInfo( directionalLight, directLight );\n\t\tdirectLight.color *= sunShadow( vEnvWorld );',
    );
    s.fragmentShader = s.fragmentShader
      .replace('#include <common>', `#include <common>\nvarying vec3 vEnvWorld;\n${ENV_GLSL}`)
      .replace('#include <lights_fragment_begin>', lights)
      .replace('#include <colorspace_fragment>', 'gl_FragColor.rgb = applyAtmosphere( gl_FragColor.rgb, vEnvWorld );\n#include <colorspace_fragment>')
      .replace('#include <fog_fragment>', '');
  };
  m.needsUpdate = true;
}
