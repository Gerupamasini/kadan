import * as THREE from 'three';
import type { BundleDesc } from './assets';
import { bundleMeshes, fetchBinary } from './assets';

export interface LayerStyle {
  color: number;
  /** draw on top of coplanar terrain (roads, water ribbons) */
  polygonOffset?: number;
  vertexColors?: boolean;
  side?: THREE.Side;
}

/**
 * A group of merged meshes loaded from one binary bundle with a single
 * shared Lambert material (one draw call per mesh in the bundle).
 */
export class FeatureLayer {
  readonly group = new THREE.Group();
  readonly material: THREE.MeshLambertMaterial;
  loaded = false;
  triangles = 0;

  constructor(readonly name: string, readonly desc: BundleDesc | undefined, style: LayerStyle) {
    this.group.name = name;
    this.material = new THREE.MeshLambertMaterial({
      color: style.color,
      vertexColors: !!style.vertexColors,
      side: style.side ?? THREE.FrontSide,
    });
    if (style.polygonOffset) {
      this.material.polygonOffset = true;
      this.material.polygonOffsetFactor = -style.polygonOffset;
      this.material.polygonOffsetUnits = -style.polygonOffset * 2;
    }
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
