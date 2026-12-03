import * as THREE from 'three';
import type { HeightField } from './collision';

export type MoveMode = 'fly' | 'ground';

export const SPEED_PRESETS: { label: string; speed: number }[] = [
  { label: '精密観察', speed: 2 },
  { label: '歩行', speed: 5 },
  { label: '通常飛行', speed: 20 },
  { label: '高速飛行', speed: 60 },
  { label: '超高速飛行', speed: 150 },
];
export const SPEED_MIN = 1;
export const SPEED_MAX = 200;
export const EYE_HEIGHT = 1.65;
const FLY_CLEARANCE = 0.6; // minimum camera height above ground in fly mode
const MAX_AGL = 1000; // max height above ground
const SHIFT_BOOST = 3;
const OUTSIDE_MARGIN = 600; // how far beyond the terrain one may fly (m)

/**
 * First-person free-flight / ground-walking controller.
 * Pointer Lock for mouse look; movement is frame-rate independent
 * (velocity * dt, sub-stepped so fast motion cannot tunnel through ridges).
 */
export class FlyControls {
  mode: MoveMode = 'fly';
  speed = 60;
  yaw = 0; // radians, 0 = looking north (-Z)
  pitch = 0;
  sensitivity = 0.0022;
  onChange?: () => void;
  onAction?: (action: 'toggleMode' | 'toGround' | 'reset' | 'preset', arg?: number) => void;
  /** called once when Pointer Lock turns out to be unavailable (drag-to-look is used instead) */
  onDragMode?: () => void;
  pointerLockAvailable = typeof HTMLElement.prototype.requestPointerLock === 'function';
  private dragging = false;
  private lastX = 0;
  private lastY = 0;

  private keys = new Set<string>();
  private euler = new THREE.Euler(0, 0, 0, 'YXZ');
  private fwd = new THREE.Vector3();
  private right = new THREE.Vector3();
  private move = new THREE.Vector3();
  private bounds: [number, number, number, number];

  constructor(
    readonly camera: THREE.PerspectiveCamera,
    readonly dom: HTMLElement,
    readonly hf: HeightField,
  ) {
    const e = hf.extent;
    this.bounds = [e[0] - OUTSIDE_MARGIN, e[1] - OUTSIDE_MARGIN, e[2] + OUTSIDE_MARGIN, e[3] + OUTSIDE_MARGIN];
    // Pointer Lock on click; dragging with the left button also turns the view
    // while unlocked, so the viewer stays usable where Pointer Lock is refused
    // (e.g. an embedded / sandboxed frame).
    const lockFailed = () => {
      if (!this.pointerLockAvailable) return;
      this.pointerLockAvailable = false;
      this.onDragMode?.();
    };
    document.addEventListener('pointerlockerror', lockFailed);
    dom.addEventListener('click', () => {
      if (document.pointerLockElement === dom || !this.pointerLockAvailable) return;
      try {
        const r = dom.requestPointerLock() as unknown as Promise<void> | undefined;
        if (r && typeof r.catch === 'function') r.catch(lockFailed);
      } catch {
        lockFailed();
      }
    });
    dom.addEventListener('mousedown', (ev) => {
      if (ev.button === 0 && document.pointerLockElement !== dom) {
        this.dragging = true;
        this.lastX = ev.clientX;
        this.lastY = ev.clientY;
      }
    });
    window.addEventListener('mouseup', () => (this.dragging = false));
    document.addEventListener('mousemove', (ev) => {
      let dx: number;
      let dy: number;
      if (document.pointerLockElement === dom) {
        dx = ev.movementX;
        dy = ev.movementY;
      } else if (this.dragging) {
        // drag-to-look: use cursor positions (movementX is unreliable without a lock)
        dx = ev.clientX - this.lastX;
        dy = ev.clientY - this.lastY;
        this.lastX = ev.clientX;
        this.lastY = ev.clientY;
      } else {
        return;
      }
      this.yaw -= dx * this.sensitivity;
      this.pitch -= dy * this.sensitivity;
      this.pitch = Math.max(-Math.PI / 2 + 0.001, Math.min(Math.PI / 2 - 0.001, this.pitch));
    });
    document.addEventListener('pointerlockchange', () => {
      if (document.pointerLockElement !== dom) this.keys.clear();
    });
    window.addEventListener('blur', () => this.keys.clear());
    dom.addEventListener('wheel', (ev) => {
      ev.preventDefault();
      this.setSpeed(this.speed * Math.pow(1.15, -Math.sign(ev.deltaY)));
    }, { passive: false });
    window.addEventListener('keydown', (ev) => this.onKey(ev, true));
    window.addEventListener('keyup', (ev) => this.onKey(ev, false));
  }

  get locked(): boolean {
    return document.pointerLockElement === this.dom;
  }

  setSpeed(v: number): void {
    this.speed = Math.min(SPEED_MAX, Math.max(SPEED_MIN, v));
    this.onChange?.();
  }

  private onKey(ev: KeyboardEvent, down: boolean): void {
    const t = ev.target as HTMLElement | null;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA')) return;
    const code = ev.code;
    if (down) {
      if (this.locked && (ev.ctrlKey || code === 'Space' || code.startsWith('Arrow'))) ev.preventDefault();
      if (!ev.repeat) {
        if (code === 'KeyF') this.onAction?.('toggleMode');
        else if (code === 'KeyG') this.onAction?.('toGround');
        else if (code === 'KeyR') this.onAction?.('reset');
        else if (/^Digit[1-5]$/.test(code)) this.onAction?.('preset', Number(code.slice(5)) - 1);
      }
      this.keys.add(code);
    } else {
      this.keys.delete(code);
    }
  }

  setPose(x: number, y: number, z: number, yaw: number, pitch: number): void {
    this.camera.position.set(x, y, z);
    this.yaw = yaw;
    this.pitch = pitch;
    this.applyRotation();
  }

  lookAt(target: THREE.Vector3): void {
    const d = target.clone().sub(this.camera.position);
    this.yaw = Math.atan2(-d.x, -d.z);
    this.pitch = Math.atan2(d.y, Math.hypot(d.x, d.z));
    this.applyRotation();
  }

  private applyRotation(): void {
    this.euler.set(this.pitch, this.yaw, 0, 'YXZ');
    this.camera.quaternion.setFromEuler(this.euler);
  }

  /** Current effective speed (m/s) including Shift boost. */
  get effectiveSpeed(): number {
    const boost = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');
    return this.speed * (boost ? SHIFT_BOOST : 1);
  }

  get isMoving(): boolean {
    for (const k of ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ControlLeft', 'ControlRight', 'KeyC', 'KeyQ', 'KeyE',
      'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight']) if (this.keys.has(k)) return true;
    return false;
  }

  update(dt: number): void {
    dt = Math.min(dt, 0.1);
    this.applyRotation();
    const k = this.keys;
    const p = this.camera.position;
    let f = 0;
    let r = 0;
    let u = 0;
    if (k.has('KeyW') || k.has('ArrowUp')) f += 1;
    if (k.has('KeyS') || k.has('ArrowDown')) f -= 1;
    if (k.has('KeyD') || k.has('ArrowRight')) r += 1;
    if (k.has('KeyA') || k.has('ArrowLeft')) r -= 1;
    if (k.has('Space') || k.has('KeyE')) u += 1;
    if (k.has('ControlLeft') || k.has('ControlRight') || k.has('KeyC') || k.has('KeyQ')) u -= 1;

    const sp = this.effectiveSpeed;
    if (this.mode === 'fly') {
      // forward follows the full view direction (incl. pitch), so diving / climbing is natural
      this.camera.getWorldDirection(this.fwd);
      this.right.set(Math.cos(this.yaw), 0, -Math.sin(this.yaw));
      this.move.set(0, 0, 0).addScaledVector(this.fwd, f).addScaledVector(this.right, r);
      this.move.y += u;
    } else {
      this.fwd.set(-Math.sin(this.yaw), 0, -Math.cos(this.yaw));
      this.right.set(Math.cos(this.yaw), 0, -Math.sin(this.yaw));
      this.move.set(0, 0, 0).addScaledVector(this.fwd, f).addScaledVector(this.right, r);
    }
    const len = this.move.length();
    if (len > 1e-6) this.move.multiplyScalar((sp * dt) / Math.max(len, 1));

    // sub-step so that each step is at most ~half a heightmap cell
    const dist = this.move.length();
    const steps = Math.max(1, Math.ceil(dist / (this.hf.res * 0.5)));
    const sx = this.move.x / steps;
    const sy = this.move.y / steps;
    const sz = this.move.z / steps;
    const b = this.bounds;
    for (let s = 0; s < steps; s++) {
      p.x = Math.min(Math.max(p.x + sx, b[0]), b[2]);
      p.z = Math.min(Math.max(p.z + sz, b[1]), b[3]);
      const g = this.hf.height(p.x, p.z);
      if (this.mode === 'fly') {
        p.y += sy;
        p.y = Math.min(Math.max(p.y, g + FLY_CLEARANCE), g + MAX_AGL);
      } else {
        p.y = g + EYE_HEIGHT;
      }
    }
    if (steps === 1 && dist === 0) {
      const g = this.hf.height(p.x, p.z);
      if (this.mode === 'ground') p.y = g + EYE_HEIGHT;
      else p.y = Math.max(p.y, g + FLY_CLEARANCE);
    }
  }
}
