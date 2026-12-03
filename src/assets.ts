import * as THREE from 'three';

/** Mesh descriptor written by scripts/meshio.py */
export interface MeshDesc {
  name: string;
  offset: [number, number, number];
  step: number;
  vertexCount: number;
  indexCount: number;
  bbox: [number, number, number, number, number, number];
  position: [number, 'u16'];
  normal?: [number, 'i8'];
  color?: [number, 'u8'];
  index: [number, 'u16' | 'u32'];
  [k: string]: unknown;
}

export interface BundleDesc {
  file: string;
  bytes: number;
  meshes: MeshDesc[];
}

export interface Place {
  id: string;
  name: string;
  pos: [number, number, number];
  yaw: number;
  pitch: number;
  /** point the camera looks at (world), when defined */
  target?: [number, number, number];
}

export interface Metadata {
  version: number;
  crs: string;
  origin: [number, number];
  origin_lonlat: [number, number];
  bounds_world: [number, number, number, number];
  image_frame_world: [number, number][];
  elevation: { min: number; max: number };
  lonlat_fit: { lon: number[]; lat: number[]; inv_x: number[]; inv_z: number[]; ref_lonlat: [number, number] };
  heightmap: { file: string; nx: number; nz: number; res: number; x0: number; z0: number; base: number; scale: number };
  terrain: Record<string, BundleDesc & { tolerance_m: number; triangles: number; rmse_m: number }>;
  water?: BundleDesc;
  roads?: BundleDesc;
  /** roads draped on the lightweight terrain (loaded only when that level is selected) */
  roads_low?: BundleDesc;
  bridges?: BundleDesc;
  buildings?: BundleDesc;
  landcover?: { file: string; x0: number; z0: number; width: number; height: number; classes: Record<string, string> };
  minimap?: { file: string; x0: number; z0: number; width: number; height: number };
  /** orthophoto ground colour (GSI 全国最新写真) */
  photo?: { file: string; x0: number; z0: number; width: number; height: number; res_m: number; source: string };
  /** trees of the 写実 map (see vegetation.ts) */
  vegetation?: import('./vegetation').VegetationDesc;
  /** surface-material masks: r 石垣, g 露岩, b 擁壁 (same grid as landcover) */
  materials?: { file: string; x0: number; z0: number; width: number; height: number; channels: Record<string, string> };
  places: Place[];
  start: Place;
  [k: string]: unknown;
}

const BASE = `${import.meta.env.BASE_URL}assets/`;

export async function fetchJSON<T>(name: string): Promise<T> {
  const r = await fetch(BASE + name);
  if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

/**
 * Hosts that cannot serve application/octet-stream (e.g. the claude.ai artifact
 * page) get the binary assets as base64 text: the page then sets
 * window.__assetSuffix = '.b64.txt' and every binary is read from name + suffix.
 */
function binarySuffix(): string {
  const s = (window as unknown as { __assetSuffix?: unknown }).__assetSuffix;
  return typeof s === 'string' ? s : '';
}

function decodeBase64(text: string): ArrayBuffer {
  const bin = atob(text.replace(/\s+/g, ''));
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out.buffer;
}

export async function fetchBinary(name: string, onProgress?: (loaded: number) => void): Promise<ArrayBuffer> {
  const suffix = binarySuffix();
  if (suffix) {
    const t = await fetch(BASE + name + suffix);
    if (!t.ok) throw new Error(`${name}${suffix}: HTTP ${t.status}`);
    const buf = decodeBase64(await t.text());
    onProgress?.(buf.byteLength);
    return buf;
  }
  const r = await fetch(BASE + name);
  if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
  if (!onProgress || !r.body) return r.arrayBuffer();
  const reader = r.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress(value.length);
  }
  const out = new Uint8Array(loaded);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  return out.buffer;
}

export function assetUrl(name: string): string {
  return BASE + name;
}

/**
 * Build a BufferGeometry from a quantised mesh. Positions stay uint16; the
 * returned mesh must be placed with position = offset and scale = step
 * (see applyQuantisation).
 */
export function buildGeometry(buf: ArrayBuffer, d: MeshDesc): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  const pos = new Uint16Array(buf, d.position[0], d.vertexCount * 3);
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3, false));
  if (d.normal) {
    const n = new Int8Array(buf, d.normal[0], d.vertexCount * 3);
    g.setAttribute('normal', new THREE.BufferAttribute(n, 3, true));
  }
  if (d.color) {
    const c = new Uint8Array(buf, d.color[0], d.vertexCount * 3);
    g.setAttribute('color', new THREE.BufferAttribute(c, 3, true));
  }
  const idx = d.index[1] === 'u16'
    ? new Uint16Array(buf, d.index[0], d.indexCount)
    : new Uint32Array(buf, d.index[0], d.indexCount);
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  // bounding volumes in local (quantised) units, from the descriptor (no scan of the data)
  const s = d.step;
  const [x0, y0, z0, x1, y1, z1] = d.bbox;
  const o = d.offset;
  g.boundingBox = new THREE.Box3(
    new THREE.Vector3((x0 - o[0]) / s, (y0 - o[1]) / s, (z0 - o[2]) / s),
    new THREE.Vector3((x1 - o[0]) / s, (y1 - o[1]) / s, (z1 - o[2]) / s),
  );
  g.boundingSphere = g.boundingBox.getBoundingSphere(new THREE.Sphere());
  return g;
}

export function applyQuantisation(obj: THREE.Object3D, d: MeshDesc): void {
  obj.position.set(d.offset[0], d.offset[1], d.offset[2]);
  obj.scale.setScalar(d.step);
  obj.matrixAutoUpdate = false;
  obj.updateMatrix();
}

export function bundleMeshes(buf: ArrayBuffer, desc: BundleDesc, material: THREE.Material): THREE.Mesh[] {
  return desc.meshes.map((d) => {
    const m = new THREE.Mesh(buildGeometry(buf, d), material);
    m.name = d.name;
    applyQuantisation(m, d);
    return m;
  });
}
