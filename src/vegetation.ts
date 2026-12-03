import * as THREE from 'three';
import { fetchBinary } from './assets';
import { ENV_GLSL, envUniforms } from './environment';

/**
 * Trees of the 写実 map: one instanced card (2 triangles) per tree.
 *
 * Seen from the side the card stands upright and shows a trunk and a crown
 * (rounded broadleaf or conical conifer); looking down it turns into a round
 * crown facing the camera, so trees read correctly from the ground and from the
 * air. The crown is shaded as a sphere/cone with the current sun and sky,
 * receives terrain shadows and aerial perspective, and is coloured with the
 * orthophoto colour of that tree. Alpha-tested (no sorting, depth-correct).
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

const vertexShader = /* glsl */ `
  attribute vec3 iPos;      // trunk base (world)
  attribute vec2 iSize;     // height, crown radius (m)
  attribute vec3 iColor;    // photo colour (sRGB 0..1)
  attribute float iType;    // 0 broadleaf, 1 conifer
  varying vec2 vUv;
  varying vec3 vColor;
  varying float vType;
  varying float vTop;
  varying float vCrown;     // crown height / card height (side view)
  varying vec3 vWorld;
  varying vec3 vRight;
  varying vec3 vUp;
  varying vec3 vFwd;
  varying float vSeed;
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
    float crownH = iType > 0.5 ? h * 0.82 : min(h * 0.66, max(2.0 * r, h * 0.5));
    float cardH = mix(h, 2.0 * r, top);
    vec3 centre = mix(iPos + vec3(0.0, h * 0.5, 0.0), iPos + vec3(0.0, h - crownH * 0.5, 0.0), top);
    vec3 wp = centre + right * (position.x * 2.0 * r) + up * ((position.y - 0.5) * cardH);
    vUv = vec2(position.x * 2.0, position.y);                  // x -1..1, y 0..1
    vColor = iColor;
    vType = iType;
    vTop = top;
    vCrown = crownH / h;
    vWorld = wp;
    vRight = right;
    vUp = up;
    vFwd = normalize(cross(right, up));
    vSeed = fract(sin(dot(iPos.xz, vec2(12.9898, 78.233))) * 43758.5453);
    gl_Position = projectionMatrix * viewMatrix * vec4(wp, 1.0);
  }
`;

const fragmentShader = /* glsl */ `
  ${ENV_GLSL}
  uniform float uPhotoNorm;
  uniform float uSunK;
  varying vec2 vUv;
  varying vec3 vColor;
  varying float vType;
  varying float vTop;
  varying float vCrown;
  varying vec3 vWorld;
  varying vec3 vRight;
  varying vec3 vUp;
  varying vec3 vFwd;
  varying float vSeed;

  float th(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float tn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(th(i), th(i + vec2(1, 0)), f.x), mix(th(i + vec2(0, 1)), th(i + vec2(1, 1)), f.x), f.y); }

  void main() {
    float x = vUv.x;          // -1..1 across the crown
    float y = vUv.y;          // 0 (base) .. 1 (top) of the card
    float conifer = vType;
    // ---- crown shape (side view): crown occupies the top vCrown of the card
    float cy = 1.0 - vCrown * 0.5;                  // crown centre
    float ry = vCrown * 0.5;
    vec2 q = vec2(x, (y - cy) / ry);                // crown-local, unit circle for a broadleaf
    float ang = atan(q.y, q.x);
    float lump = (tn(vec2(ang * 2.2 + vSeed * 17.0, vSeed * 5.0)) - 0.5) * 0.22
               + (tn(vec2(ang * 6.0, vSeed * 9.0)) - 0.5) * 0.10;
    float broad = length(q) - (0.92 + lump);
    // conifer: cone from crown base to tip, with tiers
    float t = clamp((y - (1.0 - vCrown)) / vCrown, 0.0, 1.0);   // 0 crown base .. 1 tip
    float tiers = 0.12 * (0.5 + 0.5 * sin(t * 22.0 + vSeed * 6.0));
    float cone = abs(x) - ((1.0 - t) * 0.95 + tiers * (1.0 - t)) ;
    cone = max(cone, (1.0 - vCrown) - y);
    float sideCrown = mix(broad, cone, conifer);
    // trunk below/inside the crown
    float trunkW = 0.07 + 0.03 * (1.0 - conifer);
    float trunk = max(abs(x) - trunkW * (1.0 - 0.4 * y), y - (1.0 - vCrown * 0.6));
    // ---- top view: round crown, star-ish for conifers
    float rr = length(vec2(x, (y - 0.5) * 2.0));
    float aTop = atan((y - 0.5) * 2.0, x);
    float topCrown = rr - (0.9 + (tn(vec2(aTop * 2.5 + vSeed * 13.0, 1.0)) - 0.5) * 0.25
                         + conifer * 0.08 * sin(aTop * 8.0 + vSeed * 6.0));
    float crownD = mix(sideCrown, topCrown, vTop);
    bool inCrown = crownD < 0.0;
    bool inTrunk = trunk < 0.0 && vTop < 0.5;
    if (!inCrown && !inTrunk) discard;

    vec3 col;
    if (inCrown) {
      // pseudo-normal of a sphere / cone, in world space
      vec2 lq = mix(vec2(q.x, q.y * (1.0 - 0.6 * conifer)), vec2(x, (y - 0.5) * 2.0), vTop);
      float z = sqrt(max(1.0 - dot(lq, lq) * 0.85, 0.05));
      vec3 n = normalize(vRight * lq.x + vUp * lq.y + vFwd * z);
      // foliage clumps
      vec2 fp = vec2(x * 3.0, (y + vSeed) * 3.0 / max(vCrown, 0.3));
      float clump = tn(fp * 2.0 + vSeed * 7.0) * 0.6 + tn(fp * 5.0) * 0.4;
      float ao = mix(0.55, 1.0, smoothstep(0.15, 0.85, clump)) * mix(0.75, 1.0, smoothstep(-0.6, 0.4, lq.y));
      vec3 base = pow(vColor, vec3(2.2));
      // the photo colour already contains the crown's average shading: lift it back to an albedo
      base = min(base * 1.25, vec3(0.6));
      float bl = dot(base, vec3(0.2126, 0.7152, 0.0722));
      base = max(mix(vec3(bl), base, 1.2), 0.0);                      // crowns read a little greyer than leaves
      float sh = sunShadow(vWorld);
      float ndl = max(dot(n, uSunDir), 0.0);
      float back = pow(max(dot(-vFwd, uSunDir), 0.0), 3.0) * 0.35;    // light through the leaves
      vec3 sun = uSunColor * uSunI * uSunK * (ndl + back) * sh;
      vec3 sky = mix(uAmbGround, uAmbSky, n.y * 0.5 + 0.5);
      col = base * (sky * ao + sun * mix(0.7, 1.0, ao)) / uPhotoNorm * 0.95;
    } else {
      vec3 bark = vec3(0.075, 0.06, 0.05);
      float sh = sunShadow(vWorld);
      col = bark * (uAmbSky + uSunColor * uSunI * uSunK * max(dot(vRight * x, uSunDir) * 0.5 + 0.5, 0.0) * sh) / uPhotoNorm;
    }
    gl_FragColor = vec4(envSoftClip(applyAtmosphere(col, vWorld)), 1.0);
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
  private loading: Promise<void> | null = null;
  private chunks: { geo: THREE.InstancedBufferGeometry; n: number; box: THREE.Box3 }[] = [];

  constructor(readonly desc: VegetationDesc | undefined, photoNorm: number, sunK: number) {
    this.group.name = 'vegetation';
    this.group.visible = false;
    this.material = new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: { ...envUniforms, uPhotoNorm: { value: photoNorm }, uSunK: { value: sunK } },
    });
  }

  /** load on first use (only the 写実 map needs it) */
  load(): Promise<void> {
    if (!this.desc) return Promise.resolve();
    if (!this.loading) this.loading = this.doLoad(this.desc);
    return this.loading;
  }

  private async doLoad(d: VegetationDesc): Promise<void> {
    const buf = await fetchBinary(d.file);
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
    this.loaded = true;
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
  }

  get visible(): boolean {
    return this.group.visible;
  }
}
