import * as THREE from 'three';
import './style.css';
import type { Metadata, Place } from './assets';
import { fetchJSON } from './assets';
import { BuildingLayer } from './buildings';
import { HeightField } from './collision';
import { EYE_HEIGHT, FlyControls, SPEED_PRESETS } from './controls';
import { Coordinates } from './coordinates';
import { Environment, PHOTO_HAZE, PHOTO_NORM, SUN_K, envUniforms, patchLambert } from './environment';
import { FeatureLayer } from './layers';
import { Renderer } from './render';
import { formatHours, solarPosition, sunEvent } from './sun';
import { SUN_CARTO, Terrain, loadTexture } from './terrain';
import type { Settings, TimePreset } from './ui';
import { UI } from './ui';
import { Vegetation } from './vegetation';
import { WaterLayer } from './water';

/** today's date in Japan (JST) as YYYY-MM-DD, and the current JST time in hours */
function nowJST(): { date: string; hours: number } {
  const t = new Date(Date.now() + 9 * 3600 * 1000);
  return { date: t.toISOString().slice(0, 10), hours: t.getUTCHours() + t.getUTCMinutes() / 60 };
}

async function main(): Promise<void> {
  (window as unknown as Record<string, unknown>).__booted = true;
  document.getElementById('boot-hint')?.remove();
  const meta = await fetchJSON<Metadata>('metadata.json');
  const coords = new Coordinates(meta);

  const defaults: Settings = {
    speed: 60, // initial flight speed (m/s) = 高速飛行 preset
    drawDistance: 4000,
    resolution: window.devicePixelRatio > 1.5 ? 0.75 : 1,
    quality: 'high',
    buildings: true,
    roads: true,
    water: true,
    contours: false,
    contourInterval: 5,
    mode: 'real', // 写実 map (trees) at start-up
    date: nowJST().date,
    hours: 11,
    shadows: true,
  };
  const ui = new UI(meta, defaults);
  if (window.innerWidth <= 600) document.body.classList.add('panel-hidden'); // small screens: start with the panel folded
  const r = new Renderer(document.getElementById('app')!);

  // ---------------------------------------------------------------- loading (progress by bytes)
  const total =
    meta.heightmap.nx * meta.heightmap.nz * 2 +
    meta.terrain.high.bytes +
    (meta.water?.bytes ?? 0) + (meta.roads?.bytes ?? 0) + (meta.bridges?.bytes ?? 0) + (meta.buildings?.bytes ?? 0) +
    (defaults.mode === 'real' ? (meta.vegetation?.bytes ?? 0) : 0);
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

  const env = new Environment(hf, r.hemi, r.sun, r.renderer);
  r.scene.add(env.sky);
  const water = new WaterLayer(meta, meta.water);
  water.setPhoto(photo);
  const roadStyle = { color: 0x8a8885, polygonOffset: 2 };
  const roads = new FeatureLayer('roads', meta.roads, roadStyle);
  const roadsLow = new FeatureLayer('roads-low', meta.roads_low, roadStyle); // lazy: lightweight terrain only
  roadsLow.visible = false;
  const bridges = new FeatureLayer('bridges', meta.bridges, { color: 0x8e8c90 });
  const buildings = new BuildingLayer(meta.buildings); // + lit windows at dusk and night
  for (const l of [roads, roadsLow, bridges]) patchLambert(l.material); // terrain shadows + the same haze as the terrain
  for (const l of [roads, roadsLow, bridges, buildings]) r.scene.add(l.group);
  r.scene.add(water.group);
  const gl = r.renderer.getContext();
  const msaa = (gl.getParameter(gl.SAMPLES) as number) > 0;
  const trees = new Vegetation(meta.vegetation, PHOTO_NORM, SUN_K, hf, PHOTO_HAZE, msaa);
  r.scene.add(trees.group);
  await Promise.all([
    water.load(prog), roads.load(prog), bridges.load(prog), buildings.load(prog),
    defaults.mode === 'real' ? trees.load(prog) : Promise.resolve(), // initial 写実 map: trees before the first frame
  ]);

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

  // ---------------------------------------------------------------- time of day
  const DAY_SKY = new THREE.Vector3(0.42, 0.43, 0.45);
  const DAY_GROUND = new THREE.Vector3(0.13, 0.13, 0.12);
  const WHITE = new THREE.Color(1, 1, 1);
  /** 通常: the real sun at the chosen date/time. Analysis modes: fixed daylight, cartographic NW light. */
  const isRealistic = (m: Settings['mode']) => m === 'normal' || m === 'real';
  const applyLighting = (s: Settings) => {
    const realistic = isRealistic(s.mode);
    env.setShadows(realistic && s.shadows);
    env.set(s.date, realistic ? s.hours : 11);
    const u = envUniforms;
    if (realistic) {
      terrain.setLighting(u.uSunDir.value, u.uSunColor.value, SUN_K * u.uSunI.value, u.uAmbSky.value, u.uAmbGround.value, s.shadows);
    } else {
      terrain.setLighting(SUN_CARTO, WHITE, SUN_K, DAY_SKY, DAY_GROUND, false);
      r.sun.position.copy(SUN_CARTO).multiplyScalar(1000);
      r.sun.color.copy(WHITE);
      r.sun.intensity = SUN_K * Math.PI;
      r.hemi.color.setRGB(1, 1, 1);
      r.hemi.groundColor.setRGB(0.31, 0.31, 0.31);
      r.hemi.intensity = 0.43 * Math.PI;
    }
    water.setStyle(realistic, SUN_CARTO);
    buildings.setTime(env.state.elevation, env.state.hours, realistic);
  };
  const presetHours = (kind: TimePreset, date: string): number => {
    if (kind === 'now') return nowJST().hours;
    if (kind === 'rise') return sunEvent(date, 'rise') + 0.2;
    if (kind === 'set') return sunEvent(date, 'set') + 0.08;       // just after sunset: afterglow
    if (kind === 'golden') return sunEvent(date, 'set') - 0.3;     // low golden sun, ~3 deg
    // solar noon: highest sun of the day
    let best = 12;
    let el = -90;
    for (let h = 10; h <= 13.5; h += 1 / 60) {
      const e = solarPosition(date, h).elevation;
      if (e > el) [el, best] = [e, h];
    }
    return best;
  };
  ui.onTimePreset = (kind) => {
    if (kind === 'now') ui.set('date', nowJST().date, true);
    const h = presetHours(kind, ui.settings.date);
    if (!isRealistic(ui.settings.mode)) ui.set('mode', 'normal');
    ui.set('hours', h);
    const labels: Record<TimePreset, string> = { rise: '朝日', noon: '南中', golden: '夕日', set: '日没直後', now: '現在時刻' };
    ui.toast(`${labels[kind]} ${formatHours(h)}`);
  };
  // sunset over Aobayama seen from Ohashi bridge: camera east of the bridge looking at the sun
  ui.onSunsetView = () => {
    const ohashi = meta.places.find((p) => p.id === 'ohashi');
    const h = presetHours('golden', ui.settings.date);
    if (!isRealistic(ui.settings.mode)) ui.set('mode', 'normal');
    ui.set('hours', h);
    const L = envUniforms.uSunDir.value;
    const t = ohashi?.target ?? [-79, 22, -425];
    const lh = Math.hypot(L.x, L.z) || 1;
    const cx = t[0] - (L.x / lh) * 210;
    const cz = t[2] - (L.z / lh) * 210;
    controls.mode = 'fly';
    controls.setPose(cx, hf.height(cx, cz) + 62, cz, Math.atan2(-L.x, -L.z), -0.07);
    ui.toast(`夕日 ${formatHours(h)}（大橋から青葉山）`);
  };

  // ---------------------------------------------------------------- settings
  const applyVisibility = (s: Settings) => {
    const plain = s.mode === 'model' || s.mode === 'contour';
    buildings.visible = s.buildings && !plain;
    const lowRoads = s.quality === 'low' && roadsLow.loaded;
    roads.visible = s.roads && !plain && !lowRoads;
    roadsLow.visible = s.roads && !plain && lowRoads;
    bridges.visible = s.roads && !plain;
    water.visible = s.water;
    terrain.setMode(s.mode === 'contour' ? 'model' : s.mode === 'real' ? 'normal' : s.mode, s.mode === 'real');
    // 写実: trees (loaded on first use); while shown, crowns cast shadows (shadow sweep over ground + crowns)
    const showTrees = (on: boolean) => {
      trees.visible = on;
      env.setShadowSurface(on ? trees.surface : null);
    };
    if (s.mode === 'real') {
      if (!trees.loaded) {
        ui.toast('樹木データを読み込み中…');
        void trees.load().then(() => {
          showTrees(ui.settings.mode === 'real');
          ui.toast(`樹木 ${trees.count.toLocaleString('ja-JP')} 本`);
        });
      } else showTrees(true);
    } else showTrees(false);
    terrain.setContours(s.contours || s.mode === 'contour', s.contourInterval);
    applyLighting(s);
  };
  ui.on(async (s, key) => {
    if (key === 'speed') controls.speed = s.speed;
    else if (key === 'drawDistance') r.setDrawDistance(s.drawDistance);
    else if (key === 'resolution') r.setPixelRatioScale(s.resolution);
    else if (key === 'date' || key === 'hours' || key === 'shadows') applyLighting(s);
    else if (key === 'quality') {
      ui.toast('地形を切り替え中…');
      await Promise.all([terrain.setLevel(s.quality), s.quality === 'low' ? roadsLow.load() : Promise.resolve()]);
      applyVisibility(s);
      ui.toast(`地形品質: ${s.quality === 'high' ? '高精度' : '軽量'}`);
    } else applyVisibility(s);
  });
  r.setDrawDistance(defaults.drawDistance);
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
    env.update(r.camera, Math.min(dt, 0.1));
    trees.update(r.camera);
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
        sun: isRealistic(ui.settings.mode)
          ? `${formatHours(env.state.hours)} 方位${env.state.azimuth.toFixed(0)}° 高度${env.state.elevation.toFixed(1)}°`
          : '（分析表示：固定光源）',
      });
      ui.drawMinimap(p.x, p.z, controls.yaw);
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);

  // expose for debugging / automated checks
  (window as unknown as Record<string, unknown>).__app = { THREE, r, controls, terrain, hf, coords, meta, ui, layers: { water, roads, roadsLow, bridges, buildings, trees }, env };
}

main().catch((e) => {
  console.error(e);
  const t = document.getElementById('loading-text');
  if (t) t.textContent = `読み込みに失敗しました: ${e instanceof Error ? e.message : e}`;
});
