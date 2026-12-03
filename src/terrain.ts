import * as THREE from 'three';
import type { BundleDesc, Metadata } from './assets';
import { applyQuantisation, assetUrl, buildGeometry, fetchBinary } from './assets';
import { ENV_GLSL, PHOTO_HAZE, PHOTO_NORM, PHOTO_WHITE, envUniforms } from './environment';
import { CANOPY_GLSL, canopyUniforms } from './vegetation';

export type ColorMode = 'normal' | 'landcover' | 'model' | 'elevation' | 'slope';
const MODE_ID: Record<ColorMode, number> = { normal: 0, model: 1, elevation: 2, slope: 3, landcover: 4 };

/**
 * Light directions (unit vectors towards the light).
 * - photo: the orthophoto's own sun (autumn, late morning: azimuth ~160 deg, altitude ~38 deg),
 *   so added relief shading agrees with the shading/shadows already in the photo.
 * - analytic modes: classic cartographic north-west light (azimuth 315, altitude ~48 deg).
 */
export const SUN_PHOTO = new THREE.Vector3(0.27, 0.616, 0.741).normalize();
export const SUN_CARTO = new THREE.Vector3(-0.55, 0.75, -0.45).normalize();

const vertexShader = /* glsl */ `
  varying vec3 vWorldPos;
  varying vec3 vNormal;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vNormal = normal; // terrain meshes are only translated + uniformly scaled
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const fragmentShader = /* glsl */ `
  ${ENV_GLSL}
  ${CANOPY_GLSL}
  uniform int uMode;
  uniform float uReal;       // 写実 map: haze-free photo, ground detail, forest floor, smear-free steep faces
  uniform vec3 uPhotoHaze;   // orthophoto haze (linear)
  uniform vec3 uWhite;       // 写実: white balance of the photo
  uniform bool uContours;
  uniform float uContourInterval;
  uniform vec3 uLightDir;
  uniform vec3 uSky;
  uniform vec3 uGround;
  uniform float uSun;
  uniform vec3 uSunCol;
  uniform float uUseShadow;
  uniform float uPhotoNorm;
  uniform sampler2D uPhoto;
  uniform bool uHasPhoto;
  uniform vec4 uPhotoRect;   // x0, z0, width, height (world)
  uniform sampler2D uMat;    // r: stone wall, g: exposed rock, b: concrete retaining wall
  uniform bool uHasMat;
  uniform sampler2D uLandcover;
  uniform bool uHasLandcover;
  uniform vec4 uLcRect;      // landcover & material rect
  uniform vec4 uFrame;       // target image footprint x0, z0, x1, z1
  uniform vec2 uElev;        // min, max elevation
  varying vec3 vWorldPos;
  varying vec3 vNormal;

  vec3 lin(vec3 c) { return pow(c, vec3(2.2)); }   // sRGB-ish constant -> linear

  // ---------------------------------------------------------------- noise
  float hash11(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
  float hash12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
  float vnoise(vec2 p) {
    vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), f.x), mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), f.x), f.y);
  }

  // horizontal coordinate along a steep face: the dominant horizontal axis of the face
  float alongFace(vec3 wp, vec3 fn) { return abs(fn.x) > abs(fn.z) ? wp.z : wp.x; }

  // ---------------------------------------------------------------- 石垣 (dry-stone castle wall)
  // coursed blocks ~0.6-0.9 m high, 0.9-1.9 m long, tight joints, per-stone tone, stains and moss
  vec3 masonry(vec3 wp, vec3 fn) {
    float u = alongFace(wp, fn);
    float y0 = wp.y / 0.82;
    float row = floor(y0);
    float rowJit = 0.18 * (hash11(row * 7.13) - 0.5);           // uneven course heights
    float y = fract(y0 + rowJit);
    float len = 1.05 + 1.0 * hash11(row * 3.31 + 1.7);
    float uu = u / len + hash11(row * 1.73) * 9.0;
    float col = floor(uu);
    float x = fract(uu);
    float id = hash12(vec2(row, col));
    float jd = min(min(x, 1.0 - x) * len, min(y, 1.0 - y) * 0.82);   // distance to joint (m)
    float aa = fwidth(u) + fwidth(wp.y);                            // fade joints when sub-pixel
    float joint = (1.0 - smoothstep(0.025, 0.07 + aa, jd)) * (1.0 - smoothstep(0.15, 0.4, aa));
    vec3 stone = mix(vec3(0.47, 0.46, 0.43), vec3(0.66, 0.63, 0.58), id);
    stone = mix(stone, vec3(0.62, 0.56, 0.47), step(0.8, hash12(vec2(col, row) + 7.0)) * 0.55);
    stone *= 0.88 + 0.24 * vnoise(vec2(u, wp.y) * 3.5);
    stone *= 1.0 - 0.12 * (1.0 - smoothstep(0.03, 0.25, jd));       // rounded arrises
    stone = mix(stone, stone * 0.7, smoothstep(0.55, 0.95, vnoise(vec2(u * 0.5, wp.y * 0.1))));
    stone = mix(stone, vec3(0.30, 0.34, 0.23), 0.4 * smoothstep(0.68, 1.0, vnoise(vec2(u * 0.7, wp.y * 0.7) + 3.0)));
    return mix(stone, vec3(0.15, 0.14, 0.12), joint * 0.85);
  }

  // ---------------------------------------------------------------- 露岩 (sandstone / mudstone alternation)
  // beds of irregular thickness, gently undulating; fine laminae fade out with distance
  vec3 strataU(vec3 wp, float u) {
    float y = wp.y + 0.8 * (vnoise(vec2(u * 0.02, 0.0)) - 0.5) + 0.2 * vnoise(vec2(u * 0.15, 1.7));
    float yw = y + 1.1 * vnoise(vec2(y * 0.22, 4.0));              // irregular bed thickness
    float bed = hash11(floor(yw / 1.3) * 1.37 + 5.0);
    vec3 sand = vec3(0.72, 0.65, 0.52);   // weathered sandstone
    vec3 mud  = vec3(0.50, 0.49, 0.46);   // mudstone / siltstone
    vec3 tuff = vec3(0.80, 0.78, 0.71);   // pale tuffaceous bed
    vec3 c = bed < 0.5 ? sand : (bed < 0.83 ? mud : tuff);
    float aa = fwidth(y);
    float fine = 1.0 - smoothstep(0.04, 0.18, aa);                 // detail visible only up close
    float thin = hash11(floor(yw / 0.33) * 0.731 + 11.0);
    c *= 1.0 + fine * (0.10 * thin - 0.05);
    c = mix(c, vec3(0.36, 0.32, 0.27), fine * step(0.96, thin) * 0.7);   // occasional dark seam
    c *= 0.82 + 0.28 * vnoise(vec2(u * 1.1, y * 0.06));            // vertical weathering streaks
    c = mix(c, c * 0.82, smoothstep(0.6, 0.9, vnoise(vec2(u * 0.12, y * 0.25) + 9.0)));
    return c;
  }

  // triplanar (x / z projections) blend driven by the smooth vertex normal: no seams between faces
  vec3 strata(vec3 wp, vec3 nrm) {
    vec2 w = pow(abs(nrm.xz) + 1e-3, vec2(4.0));
    w /= (w.x + w.y);
    vec3 c = vec3(0.0);
    if (w.x > 0.01) c += w.x * strataU(wp, wp.z);
    if (w.y > 0.01) c += w.y * strataU(wp, wp.x);
    return c;
  }

  // ---------------------------------------------------------------- bedrock exposure by slope
  // Whether the strata show depends on how steep the face is: soil and plants hold on
  // gentle slopes (< ~36 deg nothing shows), on steeper faces bare patches widen, and
  // above ~64 deg the face is bare except for plants on a few ledges. The patches are
  // stretched along the beds (plants root on the ledges of the softer layers).
  // Returns e: > 0 bare rock, slightly below 0 the fringe of a bare patch.
  float rockExposure(vec3 wp, vec3 nrm, float slopeDeg) {
    float expo = smoothstep(36.0, 64.0, slopeDeg);
    float u = alongFace(wp, nrm);
    float pn = vnoise(vec2(u * 0.11, wp.y * 0.42)) * 0.62 + vnoise(vec2(u * 0.43, wp.y * 1.3) + 5.0) * 0.38;
    return pn - (1.0 - expo);
  }

  // ---------------------------------------------------------------- 擁壁 (concrete retaining wall)
  vec3 concrete(vec3 wp, vec3 fn) {
    float u = alongFace(wp, fn);
    vec3 c = vec3(0.66, 0.65, 0.62) * (0.9 + 0.15 * vnoise(vec2(u, wp.y) * 1.5));
    float seam = 1.0 - smoothstep(0.0, 0.04, abs(fract(u / 6.0) - 0.5) * 6.0 - 2.95);
    c = mix(c, c * 0.7, smoothstep(0.6, 0.95, vnoise(vec2(u * 0.8, wp.y * 0.2))));
    return mix(c, c * 0.6, clamp(seam, 0.0, 1.0));
  }

  vec3 hypsometric(float t) {
    const vec3 c0 = vec3(0.16, 0.42, 0.60);
    const vec3 c1 = vec3(0.30, 0.62, 0.52);
    const vec3 c2 = vec3(0.55, 0.76, 0.42);
    const vec3 c3 = vec3(0.90, 0.86, 0.45);
    const vec3 c4 = vec3(0.89, 0.62, 0.32);
    const vec3 c5 = vec3(0.70, 0.40, 0.26);
    const vec3 c6 = vec3(0.96, 0.94, 0.92);
    t = clamp(t, 0.0, 1.0) * 6.0;
    if (t < 1.0) return mix(c0, c1, t);
    if (t < 2.0) return mix(c1, c2, t - 1.0);
    if (t < 3.0) return mix(c2, c3, t - 2.0);
    if (t < 4.0) return mix(c3, c4, t - 3.0);
    if (t < 5.0) return mix(c4, c5, t - 4.0);
    return mix(c5, c6, t - 5.0);
  }

  vec3 slopeClass(float deg) {
    if (deg < 5.0) return vec3(0.78, 0.90, 0.72);
    if (deg < 15.0) return vec3(0.98, 0.93, 0.55);
    if (deg < 30.0) return vec3(0.98, 0.70, 0.35);
    if (deg < 45.0) return vec3(0.89, 0.33, 0.24);
    return vec3(0.45, 0.12, 0.30);
  }

  float contourLine(float h, float interval, float widthPx) {
    float v = h / interval;
    float d = abs(fract(v - 0.5) - 0.5);
    float w = fwidth(v);
    return 1.0 - smoothstep(w * widthPx * 0.5, w * (widthPx * 0.5 + 1.0), d);
  }

  void main() {
    vec3 n = normalize(vNormal);
    vec3 fn = normalize(cross(dFdx(vWorldPos), dFdy(vWorldPos)));
    if (fn.y < 0.0) fn = -fn;
    float slopeDeg = degrees(acos(clamp(fn.y, 0.0, 1.0)));
    vec2 uvLc = vec2((vWorldPos.x - uLcRect.x) / uLcRect.z, (vWorldPos.z - uLcRect.y) / uLcRect.w);

    float sh = uUseShadow > 0.5 ? sunShadow(vWorldPos) : 1.0;
    float ndl = max(dot(n, uLightDir), 0.0) * sh;
    vec3 hemi = mix(uGround, uSky, n.y * 0.5 + 0.5);
    vec3 lambert = hemi + uSunCol * uSun * ndl;
    vec3 col;

    if (uMode == 0) {
      // --- photo-realistic: orthophoto under the current sun and sky (unchanged under the photo's own light)
      // gate by the smooth (vertex-normal) slope so material boundaries do not follow triangle edges
      float sSlope = degrees(acos(clamp(n.y, 0.0, 1.0)));
      vec3 photo = lin(vec3(0.86, 0.85, 0.82));
      if (uHasPhoto) {
        vec2 uv = vec2((vWorldPos.x - uPhotoRect.x) / uPhotoRect.z, (vWorldPos.z - uPhotoRect.y) / uPhotoRect.w);
        photo = texture2D(uPhoto, uv).rgb;
        // 写実: on steep faces the nadir photo is smeared down the slope -> use a blurred level there
        float smear = uReal * smoothstep(42.0, 70.0, sSlope);
        if (smear > 0.0) photo = mix(photo, texture(uPhoto, uv, 2.5).rgb, smear);
      }
      vec3 ps = pow(max(photo, 1e-4), vec3(1.0 / 2.2));
      float veg = smoothstep(0.015, 0.10, (2.0 * ps.g - ps.r - ps.b) / (ps.r + ps.g + ps.b + 1e-3));
      vec3 alb = photo;
      float skyAo = 1.0;
      if (uReal > 0.5) {
        float dist = length(vWorldPos - cameraPosition);
        // haze-free, slightly richer photo colour (the viewer adds its own aerial perspective)
        alb = max(alb - uPhotoHaze, 0.0) / (1.0 - uPhotoHaze) * uWhite;
        alb = max(mix(vec3(dot(alb, vec3(0.2126, 0.7152, 0.0722))), alb, 1.12), 0.0);
        // steep faces (the photo is smeared there): shrubs and grass tufts where the photo is
        // green, bare soil with erosion rills elsewhere
        float steep = smoothstep(45.0, 68.0, sSlope);
        if (steep > 0.0) {
          float u = alongFace(vWorldPos, n);
          vec2 f = vec2(u, vWorldPos.y);
          float bush = vnoise(f * 0.8) * 0.6 + vnoise(f * 2.6 + 9.0) * 0.4;
          vec3 shrub = alb * mix(0.4, 1.25, smoothstep(0.3, 0.72, bush));
          float rill = vnoise(vec2(u * 0.8, vWorldPos.y * 0.1)) * 0.6 + vnoise(vec2(u * 2.9, vWorldPos.y * 0.4) + 3.0) * 0.4;
          vec3 soil = mix(alb, lin(vec3(0.47, 0.41, 0.32)), 0.35) * (0.7 + 0.6 * rill);
          alb = mix(alb, mix(soil, shrub, veg), steep);
        }
        // close-range detail below the photo's 0.8 m pixels: grass clumps, soil and gravel grain
        // (each octave fades out before it gets finer than a few pixels)
        float mpp = length(fwidth(vWorldPos));
        float near = 1.0 - smoothstep(0.05, 0.45, mpp);
        if (near > 0.0) {
          vec2 g = vWorldPos.xz + vec2(vWorldPos.y * 0.7);
          float n1 = vnoise(g * 1.1);           // ~1 m patches
          float n2 = vnoise(g * 3.7 + 7.0);     // ~0.3 m tufts, stones
          float n3 = vnoise(g * 12.0 + 3.0);    // ~8 cm
          float n4 = vnoise(g * 37.0 + 1.0);    // ~3 cm grains, blades
          float grain = (n1 - 0.5) * 0.6 + (n2 - 0.5) * 0.5 * (1.0 - smoothstep(0.06, 0.15, mpp))
                      + (n3 - 0.5) * 0.45 * (1.0 - smoothstep(0.02, 0.05, mpp))
                      + (n4 - 0.5) * 0.4 * (1.0 - smoothstep(0.007, 0.016, mpp));
          vec3 d = alb * (1.0 + grain * mix(0.5, 0.85, veg));
          d = mix(d, d * vec3(1.16, 1.07, 0.74), veg * smoothstep(0.55, 0.8, n2) * 0.7);        // dry grass tufts
          d = mix(d, d * vec3(0.78, 0.94, 0.76), veg * smoothstep(0.6, 0.85, n1 + 0.2 * n3) * 0.5);   // lush clumps
          alb = mix(alb, max(d, 0.0), near);
        }
        // forest floor under the crowns of the drawn trees (the photo there shows the crowns
        // themselves): dark leaf litter and undergrowth, little sky light through the canopy
        // (closed stands only: under a lone tree the ground is just shaded)
        float lodF = treeLodFade(dist);
        vec2 cn = canopyAt(vWorldPos.xz, 0.0);
        vec2 cb = canopyAt(vWorldPos.xz, 2.5);
        float floorW = smoothstep(0.3, 0.8, cb.x) * smoothstep(0.15, 0.7, cn.x) * lodF;
        if (floorW > 0.0) {
          float fl = vnoise(vWorldPos.xz * 0.5) * 0.6 + vnoise(vWorldPos.xz * 2.1 + 4.0) * 0.4;
          vec3 litter = lin(vec3(0.28, 0.27, 0.2)) * (0.7 + 0.6 * fl);
          alb = mix(alb, mix(litter, alb * 0.55, 0.4), floorW);
        }
        float under = max(cb.x, cn.x * 0.8) * lodF;
        skyAo = 1.0 - 0.55 * under;
        // light under the canopy is filtered through the leaves: greener, less blue
        hemi *= mix(vec3(1.0), vec3(1.0, 1.04, 0.78), under);
      }
      col = alb * (hemi * skyAo + uSunCol * uSun * ndl) / uPhotoNorm;
      if (uHasMat) {
        vec3 m = texture2D(uMat, uvLc).rgb;
        vec3 rn = normalize(mix(n, fn, 0.2));
        vec3 rl = hemi * skyAo + uSunCol * uSun * max(dot(rn, uLightDir), 0.0) * sh;
        float wStone = m.r * smoothstep(26.0, 40.0, sSlope);
        float wConc = m.b * smoothstep(32.0, 48.0, sSlope);
        // 露岩: mapped / photo-bare rock (m.g), and near-vertical faces next to it
        float ctx = max(m.g, smoothstep(0.06, 0.3, texture(uMat, uvLc, 4.5).g) * smoothstep(58.0, 70.0, sSlope));
        float wRock = 0.0;
        float wSoil = 0.0;
        if (ctx > 0.001) {
          float e = rockExposure(vWorldPos, n, sSlope);
          float bare = smoothstep(-0.03, 0.05, e);
          // green in the nadir photo hides the rock on moderate slopes; on near-vertical faces
          // it is mostly canopy overhanging from the top edge, so it counts less the steeper
          float cover = veg * (1.0 - smoothstep(50.0, 72.0, sSlope));
          wRock = ctx * bare * (1.0 - 0.85 * cover);
          // weathered rock and debris fringing the bare patches
          wSoil = ctx * smoothstep(-0.16, -0.02, e) * (1.0 - bare) * (1.0 - 0.7 * cover) * smoothstep(28.0, 36.0, sSlope);
        }
        if (wSoil > 0.001) col = mix(col, lin(vec3(0.52, 0.46, 0.37)) * (0.8 + 0.35 * vnoise(vWorldPos.xz * 1.7 + vWorldPos.y)) * rl, wSoil * 0.6);
        if (wRock > 0.001) col = mix(col, lin(strata(vWorldPos, n)) * rl, wRock);
        if (wConc > 0.001) col = mix(col, lin(concrete(vWorldPos, n)) * rl, wConc);
        if (wStone > 0.001) col = mix(col, lin(masonry(vWorldPos, n)) * rl, wStone);
      }
    } else if (uMode == 4) {
      vec3 base = lin(vec3(0.89, 0.875, 0.84));
      if (uHasLandcover) base = texture2D(uLandcover, uvLc).rgb;
      col = base * lambert;
    } else if (uMode == 1) {
      col = lin(vec3(0.92, 0.90, 0.86)) * lambert;
    } else if (uMode == 2) {
      col = lin(hypsometric((vWorldPos.y - uElev.x) / (uElev.y - uElev.x))) * lambert;
    } else {
      col = lin(slopeClass(slopeDeg)) * lambert;
    }

    if (uContours) {
      float minor = contourLine(vWorldPos.y, uContourInterval, 1.0);
      float major = contourLine(vWorldPos.y, uContourInterval * 5.0, 2.2);
      col = mix(col, lin(vec3(0.40, 0.25, 0.14)), max(minor * 0.6, major * 0.9));
    }

    bool outside = vWorldPos.x < uFrame.x || vWorldPos.x > uFrame.z || vWorldPos.z < uFrame.y || vWorldPos.z > uFrame.w;
    if (outside) col *= 0.82;

    gl_FragColor = vec4(applyAtmosphere(col, vWorldPos), 1.0);
    #include <colorspace_fragment>
  }
`;

export class Terrain {
  readonly group = new THREE.Group();
  readonly material: THREE.ShaderMaterial;
  private levels = new Map<string, THREE.Mesh[]>();
  private loading = new Map<string, Promise<void>>();
  private landcoverLoading: Promise<void> | null = null;
  current = '';

  constructor(readonly meta: Metadata) {
    const lc = meta.landcover ?? meta.materials;
    const ph = meta.photo;
    const e = meta.elevation;
    const fr = meta.image_frame_world;
    const fx = fr.map((p) => p[0]);
    const fz = fr.map((p) => p[1]);
    this.material = new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: {
        uMode: { value: 0 },
        uContours: { value: false },
        uContourInterval: { value: 5 },
        uLightDir: { value: SUN_PHOTO.clone() },
        // linear-space irradiance; mirrored by the Hemisphere/Directional lights in render.ts
        uSky: { value: new THREE.Vector3(0.42, 0.43, 0.45) },
        uGround: { value: new THREE.Vector3(0.13, 0.13, 0.12) },
        uSun: { value: 0.88 },
        uSunCol: { value: new THREE.Color(1, 1, 1) },
        uUseShadow: { value: 1 },
        uPhotoNorm: { value: PHOTO_NORM },
        uReal: { value: 0 },
        uPhotoHaze: { value: PHOTO_HAZE },
        uWhite: { value: PHOTO_WHITE },
        ...envUniforms,
        ...canopyUniforms,
        uPhoto: { value: null },
        uHasPhoto: { value: false },
        uPhotoRect: { value: new THREE.Vector4(ph?.x0 ?? 0, ph?.z0 ?? 0, ph?.width ?? 1, ph?.height ?? 1) },
        uMat: { value: null },
        uHasMat: { value: false },
        uLandcover: { value: null },
        uHasLandcover: { value: false },
        uLcRect: { value: new THREE.Vector4(lc?.x0 ?? 0, lc?.z0 ?? 0, lc?.width ?? 1, lc?.height ?? 1) },
        uFrame: { value: new THREE.Vector4(Math.min(...fx), Math.min(...fz), Math.max(...fx), Math.max(...fz)) },
        uElev: { value: new THREE.Vector2(e.min, e.max) },
      },
    });
  }

  setTexture(kind: 'photo' | 'materials' | 'landcover', tex: THREE.Texture | null): void {
    const u = this.material.uniforms;
    const [t, has] = kind === 'photo' ? ['uPhoto', 'uHasPhoto'] : kind === 'materials' ? ['uMat', 'uHasMat'] : ['uLandcover', 'uHasLandcover'];
    u[t].value = tex;
    u[has].value = !!tex;
  }

  /** landcover texture is only needed by the 土地被覆 mode: load on first use */
  ensureLandcover(): Promise<void> {
    if (!this.landcoverLoading) {
      this.landcoverLoading = loadTexture(this.meta.landcover?.file, true).then((t) => this.setTexture('landcover', t));
    }
    return this.landcoverLoading;
  }

  async setLevel(name: string, onProgress?: (n: number) => void): Promise<void> {
    if (!this.levels.has(name)) {
      if (!this.loading.has(name)) this.loading.set(name, this.load(name, onProgress));
      await this.loading.get(name);
    }
    for (const [k, meshes] of this.levels) for (const m of meshes) m.visible = k === name;
    this.current = name;
  }

  private async load(name: string, onProgress?: (n: number) => void): Promise<void> {
    const desc: BundleDesc = this.meta.terrain[name];
    const buf = await fetchBinary(desc.file, onProgress);
    const meshes = desc.meshes.map((d) => {
      const m = new THREE.Mesh(buildGeometry(buf, d), this.material);
      m.name = `terrain-${name}-${d.name}`;
      applyQuantisation(m, d);
      m.visible = false;
      this.group.add(m);
      return m;
    });
    this.levels.set(name, meshes);
  }

  /** real: the 写実 map (haze-free photo, ground detail, forest floor under the trees) */
  setMode(mode: ColorMode, real = false): void {
    this.material.uniforms.uMode.value = MODE_ID[mode];
    this.material.uniforms.uReal.value = real && mode === 'normal' ? 1 : 0;
    if (mode === 'landcover') void this.ensureLandcover();
  }

  /** direct light (towards the light), its colour x irradiance, sky / ground ambient, terrain shadows */
  setLighting(dir: THREE.Vector3, color: THREE.Color, sun: number, sky: THREE.Vector3, ground: THREE.Vector3, shadows: boolean): void {
    const u = this.material.uniforms;
    (u.uLightDir.value as THREE.Vector3).copy(dir);
    (u.uSunCol.value as THREE.Color).copy(color);
    u.uSun.value = sun;
    (u.uSky.value as THREE.Vector3).copy(sky);
    (u.uGround.value as THREE.Vector3).copy(ground);
    u.uUseShadow.value = shadows ? 1 : 0;
  }

  setContours(on: boolean, interval: number): void {
    this.material.uniforms.uContours.value = on;
    this.material.uniforms.uContourInterval.value = interval;
  }

  triangleCount(name = this.current): number {
    return (this.levels.get(name) ?? []).reduce((s, m) => s + (m.geometry.index?.count ?? 0) / 3, 0);
  }
}

/**
 * Load a georeferenced raster (row 0 = north edge = v 0, hence flipY = false).
 * srgb: colour image (decoded to linear by the GPU); otherwise raw data (masks).
 */
export function loadTexture(file: string | undefined, srgb: boolean): Promise<THREE.Texture | null> {
  if (!file) return Promise.resolve(null);
  return new Promise((resolve) => {
    new THREE.TextureLoader().load(assetUrl(file), (t) => {
      t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      t.flipY = false;
      t.needsUpdate = true;
      t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
      t.magFilter = THREE.LinearFilter;
      t.minFilter = THREE.LinearMipmapLinearFilter;
      t.anisotropy = 8;
      resolve(t);
    }, undefined, () => resolve(null));
  });
}
