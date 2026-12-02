import * as THREE from 'three';
import type { BundleDesc, Metadata } from './assets';
import { bundleMeshes, fetchBinary } from './assets';
import { ENV_GLSL, PHOTO_NORM, SUN_K, envUniforms } from './environment';

/**
 * Water surfaces (Hirose river, ponds, streams).
 *
 * Realistic mode: the body colour is the orthophoto's own water colour (the
 * Hirose is a dark green-grey there, with pale riffles over gravel), lit by the
 * same sky and sun as the terrain. On top: a Fresnel reflection of the analytic
 * sky (low rays see the banks instead), the sun's glitter path and ripples from a
 * few travelling waves. No reflection render pass, no transparency.
 * Stylised mode (analysis views): a flat blue.
 */
const vertexShader = /* glsl */ `
  varying vec3 vWorldPos;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const fragmentShader = /* glsl */ `
  ${ENV_GLSL}
  uniform sampler2D uPhoto;
  uniform bool uHasPhoto;
  uniform vec4 uPhotoRect;
  uniform int uStyle;           // 0 realistic, 1 stylised
  uniform vec3 uFlatLight;      // stylised: light direction
  uniform float uPhotoNorm;
  uniform float uSunK;
  varying vec3 vWorldPos;

  vec3 lin(vec3 c) { return pow(c, vec3(2.2)); }
  float wh(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float wn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(wh(i), wh(i + vec2(1, 0)), f.x), mix(wh(i + vec2(0, 1)), wh(i + vec2(1, 1)), f.x), f.y); }

  // gradient of a sum of travelling waves (metres); fades out below the pixel size
  vec2 rippleGrad(vec2 p, float t, float pix) {
    vec2 g = vec2(0.0);
    // domain warp + patchy amplitude: breaks the regular interference pattern of a few sines
    p += vec2(wn(p * 0.11 + vec2(0.0, t * 0.05)), wn(p * 0.11 + 7.3 - vec2(t * 0.05, 0.0))) * 4.0;
    float patchy = 0.45 + 0.9 * wn(p * 0.035 + 2.0);
    for (int i = 0; i < 6; i++) {
      float fi = float(i);
      float ang = fi * 2.399 + 0.3;
      float wl = 6.0 / pow(1.55, fi);                 // 6 m .. 0.7 m
      float k = 6.2831853 / wl;
      vec2 dir = vec2(cos(ang), sin(ang));
      float amp = 0.004 * wl * patchy * (1.0 - smoothstep(0.25, 0.6, pix / wl));
      float w = sqrt(9.81 * k);
      g += dir * k * amp * cos(dot(dir, p) * k - w * t * 0.6 + fi * 1.7);
    }
    return g;
  }

  void main() {
    vec3 V = normalize(cameraPosition - vWorldPos);
    float dist = length(cameraPosition - vWorldPos);
    vec3 col;
    if (uStyle == 1) {
      vec3 base = lin(vec3(0.37, 0.62, 0.82));
      col = base * (mix(uAmbGround, uAmbSky, 1.0) + uSunK * max(uFlatLight.y, 0.0));
    } else {
      vec3 body = lin(vec3(0.22, 0.28, 0.28));
      if (uHasPhoto) {
        vec2 uv = (vWorldPos.xz - uPhotoRect.xy) / uPhotoRect.zw;
        body = texture2D(uPhoto, uv).rgb;
      }
      float sh = sunShadow(vWorldPos);
      vec3 L = uSunDir;
      vec3 sunIrr = uSunColor * uSunI * uSunK * max(L.y, 0.0) * sh;
      vec3 diffuse = body * (uAmbSky + sunIrr) / uPhotoNorm;

      float pix = length(fwidth(vWorldPos.xz));
      vec2 g = rippleGrad(vWorldPos.xz, uTime, pix);
      vec3 n = normalize(vec3(-g.x, 1.0, -g.y));
      vec3 R = reflect(-V, n);
      R.y = max(R.y, 0.002);
      R = normalize(R);
      vec3 refl = skyRadiance(R);
      // rays skimming the surface meet the banks and trees, not the sky
      vec3 bank = body * uAmbSky / uPhotoNorm * 0.75;
      refl = mix(bank, refl, smoothstep(0.03, 0.2, R.y));
      float F = 0.02 + 0.98 * pow(1.0 - max(dot(n, V), 0.0), 5.0);
      col = mix(diffuse, refl, F * 0.9);
      // sun glitter: sharp highlight + broad sheen, only where the sun reaches
      vec3 Hh = normalize(L + V);
      float nh = max(dot(n, Hh), 0.0);
      float spec = pow(nh, 900.0) * 9.0 + pow(nh, 120.0) * 0.35;
      col += uSunColor * uSunI * spec * sh * step(0.0, L.y) * (1.0 - smoothstep(800.0, 2500.0, dist) * 0.7);
    }
    col = applyAtmosphere(col, vWorldPos);
    gl_FragColor = vec4(envSoftClip(col), 1.0);
    #include <colorspace_fragment>
  }
`;

export class WaterLayer {
  readonly group = new THREE.Group();
  readonly material: THREE.ShaderMaterial;
  loaded = false;
  triangles = 0;

  constructor(readonly meta: Metadata, readonly desc: BundleDesc | undefined) {
    const ph = meta.photo;
    this.material = new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: {
        ...envUniforms,
        uPhoto: { value: null },
        uHasPhoto: { value: false },
        uPhotoRect: { value: new THREE.Vector4(ph?.x0 ?? 0, ph?.z0 ?? 0, ph?.width ?? 1, ph?.height ?? 1) },
        uStyle: { value: 0 },
        uFlatLight: { value: new THREE.Vector3(0, 1, 0) },
        uPhotoNorm: { value: PHOTO_NORM },
        uSunK: { value: SUN_K },
      },
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -2,
    });
    this.group.name = 'water';
  }

  setPhoto(tex: THREE.Texture | null): void {
    this.material.uniforms.uPhoto.value = tex;
    this.material.uniforms.uHasPhoto.value = !!tex;
  }

  /** realistic (photo + sky reflection) or stylised flat blue lit from `light` */
  setStyle(realistic: boolean, light: THREE.Vector3): void {
    this.material.uniforms.uStyle.value = realistic ? 0 : 1;
    (this.material.uniforms.uFlatLight.value as THREE.Vector3).copy(light);
  }

  async load(onProgress?: (n: number) => void): Promise<void> {
    if (!this.desc || this.loaded) return;
    const buf = await fetchBinary(this.desc.file, onProgress);
    for (const m of bundleMeshes(buf, this.desc, this.material)) {
      this.group.add(m);
      this.triangles += (m.geometry.index?.count ?? 0) / 3;
    }
    this.loaded = true;
  }

  set visible(v: boolean) {
    this.group.visible = v;
  }

  get visible(): boolean {
    return this.group.visible;
  }
}
