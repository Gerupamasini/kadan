import * as THREE from 'three';
import './style.css';
import type { Metadata, Place } from './assets';
import { fetchJSON } from './assets';
import { HeightField } from './collision';
import { EYE_HEIGHT, FlyControls, SPEED_PRESETS } from './controls';
import { Coordinates } from './coordinates';
import { FeatureLayer } from './layers';
import { Renderer } from './render';
import { SUN_CARTO, SUN_PHOTO, Terrain, loadTexture } from './terrain';
import type { Settings } from './ui';
import { UI } from './ui';

async function main(): Promise<void> {
  (window as unknown as Record<string, unknown>).__booted = true;
  document.getElementById('boot-hint')?.remove();
  const meta = await fetchJSON<Metadata>('metadata.json');
  const coords = new Coordinates(meta);

  const defaults: Settings = {
    speed: 20,
    drawDistance: 4000,
    resolution: window.devicePixelRatio > 1.5 ? 0.75 : 1,
    quality: 'high',
    buildings: true,
    roads: true,
    water: true,
    contours: false,
    contourInterval: 5,
    mode: 'normal',
  };
  const ui = new UI(meta, defaults);
  if (window.innerWidth <= 600) document.body.classList.add('panel-hidden'); // small screens: start with the panel folded
  const r = new Renderer(document.getElementById('app')!);

  // ---------------------------------------------------------------- loading (progress by bytes)
  const total =
    meta.heightmap.nx * meta.heightmap.nz * 2 +
    meta.terrain.high.bytes +
    (meta.water?.bytes ?? 0) + (meta.roads?.bytes ?? 0) + (meta.bridges?.bytes ?? 0) + (meta.buildings?.bytes ?? 0);
  let loaded = 0;
  const prog = (n: number) => {
    loaded += n;
    ui.setLoading('データを読み込み中…', Math.min(1, loaded / total));
  };
  ui.setLoading('データを読み込み中…', 0);

  const [hf, photo, materials] = await Promise.all([
    HeightField.load(meta.heightmap, prog),
    loadTexture(meta.photo?.file, true),
    loadTexture(meta.materials?.file, false),
  ]);
  const terrain = new Terrain(meta);
  terrain.setTexture('photo', photo);
  terrain.setTexture('materials', materials);
  r.scene.add(terrain.group);
  await terrain.setLevel(defaults.quality, prog);

  const water = new FeatureLayer('water', meta.water, { color: 0x5f9fd0, polygonOffset: 1 });
  const roadStyle = { color: 0x8a8885, polygonOffset: 2 };
  const roads = new FeatureLayer('roads', meta.roads, roadStyle);
  const roadsLow = new FeatureLayer('roads-low', meta.roads_low, roadStyle); // lazy: lightweight terrain only
  roadsLow.visible = false;
  const bridges = new FeatureLayer('bridges', meta.bridges, { color: 0x8e8c90 });
  const buildings = new FeatureLayer('buildings', meta.buildings, { color: 0xdedcd8 });
  for (const l of [water, roads, roadsLow, bridges, buildings]) r.scene.add(l.group);
  await Promise.all([water.load(prog), roads.load(prog), bridges.load(prog), buildings.load(prog)]);

  // ---------------------------------------------------------------- controls
  const controls = new FlyControls(r.camera, r.renderer.domElement, hf);
  controls.onDragMode = () => {
    document.body.classList.add('drag-look');
    const strong = document.querySelector('#start-hint strong');
    if (strong) strong.textContent = 'ドラッグで視点操作・キーボードで移動';
    ui.toast('この環境ではマウスロックが使えないため、ドラッグで視点を操作します');
  };
  if (!controls.pointerLockAvailable) controls.onDragMode();
  controls.speed = defaults.speed;
  const goPlace = (p: Place) => {
    controls.mode = 'fly';
    controls.setPose(p.pos[0], p.pos[1], p.pos[2], p.yaw, p.pitch);
    ui.toast(p.name);
  };
  goPlace(meta.start);

  let flySpeed = defaults.speed;
  controls.onChange = () => ui.set('speed', controls.speed, true);
  controls.onAction = (a, arg) => {
    const p = r.camera.position;
    if (a === 'toggleMode') {
      if (controls.mode === 'fly') {
        flySpeed = controls.speed;
        controls.mode = 'ground';
        controls.speed = 5;
        p.y = hf.height(p.x, p.z) + EYE_HEIGHT;
        controls.pitch = Math.max(-0.4, Math.min(0.4, controls.pitch));
        ui.toast('地上探索モード（視点高 1.65 m）');
      } else {
        controls.mode = 'fly';
        controls.speed = flySpeed;
        ui.toast('自由飛行モード');
      }
      ui.set('speed', controls.speed, true);
    } else if (a === 'toGround') {
      p.y = hf.height(p.x, p.z) + (controls.mode === 'fly' ? 3 : EYE_HEIGHT);
      ui.toast('地表付近へ移動');
    } else if (a === 'reset') {
      goPlace(meta.start);
      ui.set('speed', (controls.speed = defaults.speed), true);
    } else if (a === 'preset' && arg !== undefined) {
      controls.speed = SPEED_PRESETS[arg].speed;
      ui.set('speed', controls.speed, true);
      ui.toast(`${SPEED_PRESETS[arg].label} ${SPEED_PRESETS[arg].speed} m/s`);
    }
  };

  const teleportTo = (x: number, z: number, label: string) => {
    const [bx0, bz0, bx1, bz1] = meta.bounds_world;
    if (x < bx0 - 500 || x > bx1 + 500 || z < bz0 - 500 || z > bz1 + 500) {
      ui.toast('範囲外の地点です');
      return;
    }
    const p = r.camera.position;
    const g = hf.height(x, z);
    if (controls.mode === 'ground') p.set(x, g + EYE_HEIGHT, z);
    else p.set(x, g + Math.max(30, p.y - hf.height(p.x, p.z)), z);
    ui.toast(label);
  };
  ui.onPlace = goPlace;
  ui.onMinimapClick = (x, z) => teleportTo(x, z, 'テレポート');
  ui.onTeleportLonLat = (lon, lat) => {
    const [x, z] = coords.toWorld(lon, lat);
    teleportTo(x, z, `${lat.toFixed(5)}, ${lon.toFixed(5)} へ移動`);
  };
  // T: teleport to the terrain point under the screen centre (single on-demand raycast)
  const ray = new THREE.Raycaster();
  window.addEventListener('keydown', (ev) => {
    if (ev.code !== 'KeyT' || ev.repeat || !controls.locked) return;
    ray.setFromCamera(new THREE.Vector2(0, 0), r.camera);
    ray.far = r.drawDistance;
    const hit = ray.intersectObjects(terrain.group.children.filter((m) => m.visible), false)[0];
    if (hit) teleportTo(hit.point.x, hit.point.z, '視点先へテレポート');
  });

  // ---------------------------------------------------------------- settings
  const applyVisibility = (s: Settings) => {
    const plain = s.mode === 'model' || s.mode === 'contour';
    buildings.visible = s.buildings && !plain;
    const lowRoads = s.quality === 'low' && roadsLow.loaded;
    roads.visible = s.roads && !plain && !lowRoads;
    roadsLow.visible = s.roads && !plain && lowRoads;
    bridges.visible = s.roads && !plain;
    water.visible = s.water;
    terrain.setMode(s.mode === 'contour' ? 'model' : s.mode);
    // buildings / roads share the terrain's light: photo sun in 通常, cartographic NW light otherwise
    r.sun.position.copy(s.mode === 'normal' ? SUN_PHOTO : SUN_CARTO).multiplyScalar(1000);
    terrain.setContours(s.contours || s.mode === 'contour', s.contourInterval);
  };
  ui.on(async (s, key) => {
    if (key === 'speed') controls.speed = s.speed;
    else if (key === 'drawDistance') {
      r.setDrawDistance(s.drawDistance);
      terrain.setFog(s.drawDistance * 0.55, s.drawDistance, r.scene.background as THREE.Color);
    } else if (key === 'resolution') r.setPixelRatioScale(s.resolution);
    else if (key === 'quality') {
      ui.toast('地形を切り替え中…');
      await Promise.all([terrain.setLevel(s.quality), s.quality === 'low' ? roadsLow.load() : Promise.resolve()]);
      applyVisibility(s);
      ui.toast(`地形品質: ${s.quality === 'high' ? '高精度' : '軽量'}`);
    } else applyVisibility(s);
  });
  r.setDrawDistance(defaults.drawDistance);
  terrain.setFog(defaults.drawDistance * 0.55, defaults.drawDistance, r.scene.background as THREE.Color);
  r.setPixelRatioScale(defaults.resolution);
  applyVisibility(ui.settings);

  // hide the start hint after the first interaction (drag-look mode never locks the pointer)
  const interacted = () => document.body.classList.add('interacted');
  r.renderer.domElement.addEventListener('mousedown', interacted, { once: true });
  window.addEventListener('keydown', interacted, { once: true });

  // pointer lock state + guard against Ctrl+W closing the tab while flying
  document.addEventListener('pointerlockchange', () => ui.setLocked(controls.locked));
  window.addEventListener('beforeunload', (ev) => {
    if (controls.locked) {
      ev.preventDefault();
      ev.returnValue = '';
    }
  });

  ui.setLoading(null);

  // ---------------------------------------------------------------- loop
  let last = performance.now();
  let frames = 0;
  let fpsT = last;
  let fps = 0;
  let hudT = 0;
  const loop = (now: number) => {
    const dt = (now - last) / 1000;
    last = now;
    controls.update(dt);
    const p = r.camera.position;
    const ground = hf.height(p.x, p.z);
    r.updateNear(p.y - ground);
    r.render();
    frames++;
    if (now - fpsT >= 500) {
      fps = (frames * 1000) / (now - fpsT);
      frames = 0;
      fpsT = now;
    }
    if (now - hudT > 100) {
      hudT = now;
      const info = r.renderer.info.render;
      const [lon, lat] = coords.toLonLat(p.x, p.z);
      ui.updateHud({
        lon, lat, camY: p.y, ground, overWater: hf.isWater(p.x, p.z),
        speed: controls.isMoving ? controls.effectiveSpeed : controls.speed,
        mode: controls.mode === 'fly' ? '自由飛行' : '地上探索',
        fps, triangles: info.triangles, calls: info.calls,
      });
      ui.drawMinimap(p.x, p.z, controls.yaw);
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);

  // expose for debugging / automated checks
  (window as unknown as Record<string, unknown>).__app = { THREE, r, controls, terrain, hf, coords, meta, ui, layers: { water, roads, roadsLow, bridges, buildings } };
}

main().catch((e) => {
  console.error(e);
  const t = document.getElementById('loading-text');
  if (t) t.textContent = `読み込みに失敗しました: ${e instanceof Error ? e.message : e}`;
});
