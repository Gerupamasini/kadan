import * as THREE from 'three';
import { envUniforms } from './environment';

export const SKY_COLOR = new THREE.Color(0xdfe7ee);

/** Renderer, scene, camera and the two lights shared by all built-in materials. */
export class Renderer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly sun: THREE.DirectionalLight;
  readonly hemi: THREE.HemisphereLight;
  pixelRatioScale = 1;
  drawDistance = 4000;
  private lastNear = 0;

  constructor(container: HTMLElement) {
    // opaque drawing buffer: three.js would request alpha: true, and soft (alpha-to-coverage)
    // tree edges would then let the page show through the canvas
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('webgl2', {
      alpha: false, antialias: true, depth: true, stencil: false, powerPreference: 'high-performance',
    }) ?? undefined;
    this.renderer = new THREE.WebGLRenderer({ canvas, context, antialias: true, powerPreference: 'high-performance', stencil: false });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = false;
    this.renderer.setClearColor(SKY_COLOR);
    this.renderer.info.autoReset = true;
    container.appendChild(this.renderer.domElement);

    this.scene.background = SKY_COLOR;
    // haze is applied in every shader (environment.ts applyAtmosphere), not by THREE.Fog
    this.scene.fog = null;
    this.scene.matrixWorldAutoUpdate = true;

    this.camera = new THREE.PerspectiveCamera(65, 1, 0.3, this.drawDistance);
    this.camera.rotation.order = 'YXZ';

    // Hemisphere + one directional "sun" from the north-west (classic relief lighting).
    // Intensities = terrain shader irradiance x PI (three.js Lambert BRDF = albedo / PI).
    this.hemi = new THREE.HemisphereLight(0xffffff, 0x9a9a98, 0.43 * Math.PI);
    this.scene.add(this.hemi);
    this.sun = new THREE.DirectionalLight(0xffffff, 0.88 * Math.PI);
    this.sun.position.set(-0.55, 0.75, -0.45).multiplyScalar(1000);
    this.sun.castShadow = false;
    this.scene.add(this.sun);

    this.setPixelRatioScale(1);
    window.addEventListener('resize', () => this.resize());
    this.resize();
  }

  /** scale relative to min(devicePixelRatio, 2) */
  setPixelRatioScale(s: number): void {
    this.pixelRatioScale = s;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(Math.max(0.35, dpr * s));
    this.resize();
  }

  setDrawDistance(d: number): void {
    this.drawDistance = d;
    this.camera.far = d;
    envUniforms.uFogNear.value = d * 0.55;
    envUniforms.uFogFar.value = d;
    this.camera.updateProjectionMatrix();
  }

  /** Adapt the near plane to the height above ground for depth precision. */
  updateNear(agl: number): void {
    const near = Math.min(Math.max(agl * 0.2, 0.25), 25);
    if (Math.abs(near - this.lastNear) / near > 0.15) {
      this.camera.near = near;
      this.camera.updateProjectionMatrix();
      this.lastNear = near;
    }
  }

  resize(): void {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  render(): void {
    this.renderer.render(this.scene, this.camera);
  }
}
