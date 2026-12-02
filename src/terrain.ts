import * as THREE from 'three';
import type { BundleDesc, Metadata } from './assets';
import { applyQuantisation, assetUrl, buildGeometry, fetchBinary } from './assets';

export type ColorMode = 'normal' | 'model' | 'elevation' | 'slope';
const MODE_ID: Record<ColorMode, number> = { normal: 0, model: 1, elevation: 2, slope: 3 };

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
  uniform int uMode;
  uniform bool uContours;
  uniform float uContourInterval;
  uniform vec3 uLightDir;
  uniform vec3 uSky;
  uniform vec3 uGround;
  uniform float uSun;
  uniform sampler2D uLandcover;
  uniform bool uHasLandcover;
  uniform vec4 uLcRect;      // x0, z0, width, height (world)
  uniform vec4 uFrame;       // target image footprint x0, z0, x1, z1
  uniform vec2 uElev;        // min, max elevation
  uniform vec3 uFogColor;
  uniform float uFogNear;
  uniform float uFogFar;
  varying vec3 vWorldPos;
  varying vec3 vNormal;

  vec3 lin(vec3 c) { return pow(c, vec3(2.2)); }   // sRGB-ish constant -> linear

  vec3 hypsometric(float t) {
    // low (river plain) -> terrace -> hills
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
    float d = abs(fract(v - 0.5) - 0.5);   // distance to nearest line in "interval" units
    float w = fwidth(v);
    return 1.0 - smoothstep(w * widthPx * 0.5, w * (widthPx * 0.5 + 1.0), d);
  }

  void main() {
    vec3 n = normalize(vNormal);
    vec3 fn = normalize(cross(dFdx(vWorldPos), dFdy(vWorldPos)));
    if (fn.y < 0.0) fn = -fn;
    float slopeDeg = degrees(acos(clamp(fn.y, 0.0, 1.0)));

    vec3 base;
    if (uMode == 0) {
      base = lin(vec3(0.89, 0.875, 0.84));
      if (uHasLandcover) {
        vec2 uv = vec2((vWorldPos.x - uLcRect.x) / uLcRect.z, (vWorldPos.z - uLcRect.y) / uLcRect.w);
        base = texture2D(uLandcover, uv).rgb;
      }
    } else if (uMode == 1) {
      base = lin(vec3(0.92, 0.90, 0.86));
    } else if (uMode == 2) {
      base = lin(hypsometric((vWorldPos.y - uElev.x) / (uElev.y - uElev.x)));
    } else {
      base = lin(slopeClass(slopeDeg));
    }

    // Lambert: directional key light + hemisphere ambient
    float ndl = max(dot(n, uLightDir), 0.0);
    vec3 hemi = mix(uGround, uSky, n.y * 0.5 + 0.5);
    vec3 col = base * (hemi + uSun * ndl);

    if (uContours) {
      float minor = contourLine(vWorldPos.y, uContourInterval, 1.0);
      float major = contourLine(vWorldPos.y, uContourInterval * 5.0, 2.2);
      col = mix(col, lin(vec3(0.40, 0.25, 0.14)), max(minor * 0.6, major * 0.9));
    }

    // dim the margin outside the target map frame slightly
    bool outside = vWorldPos.x < uFrame.x || vWorldPos.x > uFrame.z || vWorldPos.z < uFrame.y || vWorldPos.z > uFrame.w;
    if (outside) col *= 0.82;

    float dist = length(vWorldPos - cameraPosition);
    float fog = smoothstep(uFogNear, uFogFar, dist);
    gl_FragColor = vec4(mix(col, uFogColor, fog), 1.0);
    #include <colorspace_fragment>
  }
`;

export class Terrain {
  readonly group = new THREE.Group();
  readonly material: THREE.ShaderMaterial;
  private levels = new Map<string, THREE.Mesh[]>();
  private loading = new Map<string, Promise<void>>();
  current = '';

  constructor(readonly meta: Metadata, landcover: THREE.Texture | null) {
    const lc = meta.landcover;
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
        uLightDir: { value: new THREE.Vector3(-0.55, 0.75, -0.45).normalize() },
        // linear-space irradiance; mirrored by the Hemisphere/Directional lights in render.ts
        uSky: { value: new THREE.Vector3(0.42, 0.43, 0.45) },
        uGround: { value: new THREE.Vector3(0.13, 0.13, 0.12) },
        uSun: { value: 0.88 },
        uLandcover: { value: landcover },
        uHasLandcover: { value: !!landcover },
        uLcRect: { value: new THREE.Vector4(lc?.x0 ?? 0, lc?.z0 ?? 0, lc?.width ?? 1, lc?.height ?? 1) },
        uFrame: { value: new THREE.Vector4(Math.min(...fx), Math.min(...fz), Math.max(...fx), Math.max(...fz)) },
        uElev: { value: new THREE.Vector2(e.min, e.max) },
        uFogColor: { value: new THREE.Color(0xdde6ee) },
        uFogNear: { value: 2500 },
        uFogFar: { value: 4000 },
      },
    });
  }

  get levelNames(): string[] {
    return Object.keys(this.meta.terrain);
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

  setMode(mode: ColorMode): void {
    this.material.uniforms.uMode.value = MODE_ID[mode];
  }

  setContours(on: boolean, interval: number): void {
    this.material.uniforms.uContours.value = on;
    this.material.uniforms.uContourInterval.value = interval;
  }

  setFog(near: number, far: number, color: THREE.Color): void {
    this.material.uniforms.uFogNear.value = near;
    this.material.uniforms.uFogFar.value = far;
    (this.material.uniforms.uFogColor.value as THREE.Color).copy(color);
  }

  triangleCount(name = this.current): number {
    return (this.levels.get(name) ?? []).reduce((s, m) => s + (m.geometry.index?.count ?? 0) / 3, 0);
  }
}

export function loadLandcover(meta: Metadata): Promise<THREE.Texture | null> {
  if (!meta.landcover) return Promise.resolve(null);
  return new Promise((resolve) => {
    new THREE.TextureLoader().load(assetUrl(meta.landcover!.file), (t) => {
      t.colorSpace = THREE.SRGBColorSpace;
      t.flipY = false; // row 0 of the PNG = north edge = v 0 (see uLcRect)
      t.needsUpdate = true;
      t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
      t.magFilter = THREE.LinearFilter;
      t.minFilter = THREE.LinearMipmapLinearFilter;
      t.anisotropy = 4;
      resolve(t);
    }, undefined, () => resolve(null));
  });
}
