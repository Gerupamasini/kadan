/*
 * Automated browser check (optional; needs Playwright + Chromium).
 *
 *   npm run dev            # or: npm run build && npm run preview
 *   node scripts/browser_check.cjs [url]
 *
 * - loads the app, records triangles / draw calls at every preset view
 * - movement: frame-rate independence (same input, dt = 1/120 .. 1/10)
 * - high-speed stability: 450 m/s dive across the map at 10 and 30 fps,
 *   minimum height above ground must stay >= fly clearance (no tunnelling)
 * - ground mode: eye height stays 1.65 m while walking over the castle cliff
 * - renders an orthographic top view of the reference-image frame
 *   (data/processed/ortho_render.png) for the overlay check in validate_data.py
 * Results -> data/processed/browser_check.json
 */
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const url = process.argv[2] || 'http://localhost:5173/';
const OUT = path.join(__dirname, '..', 'data', 'processed');

(async () => {
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  const t0 = Date.now();
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForFunction(() => document.getElementById('loading')?.classList.contains('done'), null, { timeout: 180000 });
  const loadMs = Date.now() - t0;
  const transferred = await page.evaluate(() =>
    performance.getEntriesByType('resource').reduce((s, e) => s + (e.transferSize || e.encodedBodySize || 0), 0));

  const result = await page.evaluate(async () => {
    const a = window.__app;
    const { r, controls, hf, meta } = a;
    const frame = () => new Promise((res) => requestAnimationFrame(() => requestAnimationFrame(res)));
    const out = { views: [], movement: {} };
    // --- render counters at every preset view (normal mode, all layers on; the app starts in 写実)
    a.ui.set('mode', 'normal');
    for (const p of [meta.start, ...meta.places]) {
      controls.setPose(p.pos[0], p.pos[1], p.pos[2], p.yaw, p.pitch);
      await frame();
      r.render();
      const i = r.renderer.info.render;
      out.views.push({ name: p.name, triangles: i.triangles, calls: i.calls });
    }
    // --- the same views in the 写実 map (trees on, distance LOD as in the app loop)
    a.ui.set('mode', 'real');
    await a.layers.trees.load();
    out.views_real = [];
    for (const p of [meta.start, ...meta.places]) {
      controls.setPose(p.pos[0], p.pos[1], p.pos[2], p.yaw, p.pitch);
      await frame();
      a.layers.trees.update(r.camera);
      r.render();
      const i = r.renderer.info.render;
      out.views_real.push({ name: p.name, triangles: i.triangles, calls: i.calls, trees_drawn: a.layers.trees.drawn });
    }
    out.trees_total = a.layers.trees.count;
    a.ui.set('mode', 'normal');
    // stop the app loop from moving the camera while we simulate
    const realUpdate = controls.update.bind(controls);
    controls.update = () => {};
    const keys = controls.keys;
    const sim = (dt, seconds) => {
      const n = Math.round(seconds / dt);
      let minAgl = Infinity;
      let nan = false;
      for (let k = 0; k < n; k++) {
        realUpdate(dt);
        const p = r.camera.position;
        if (!Number.isFinite(p.x + p.y + p.z)) nan = true;
        minAgl = Math.min(minAgl, p.y - hf.height(p.x, p.z));
      }
      return { minAgl, nan };
    };
    // --- frame-rate independence: level flight north for 2 s at 20 m/s
    const disp = [];
    for (const dt of [1 / 120, 1 / 60, 1 / 30, 1 / 10]) {
      controls.mode = 'fly';
      controls.speed = 20;
      controls.setPose(0, 300, 400, 0, 0);
      keys.clear(); keys.add('KeyW');
      sim(dt, 2);
      disp.push({ dt: +dt.toFixed(4), distance_m: +(400 - r.camera.position.z).toFixed(3) });
    }
    out.movement.frame_rate_independence = disp;
    // --- high speed dive (150 m/s x Shift 3 = 450 m/s) towards the castle cliff, then across the map
    const dives = [];
    for (const dt of [1 / 30, 1 / 10]) {
      controls.mode = 'fly';
      controls.speed = 150;
      controls.setPose(600, 400, 700, Math.atan2(600 + 360, 700 - 120), -0.6);
      keys.clear(); keys.add('KeyW'); keys.add('ShiftLeft');
      const s1 = sim(dt, 6);
      keys.add('KeyD');
      const s2 = sim(dt, 6);
      dives.push({ dt: +dt.toFixed(4), speed_mps: controls.effectiveSpeed, min_agl_m: +Math.min(s1.minAgl, s2.minAgl).toFixed(3),
        nan: s1.nan || s2.nan, final: r.camera.position.toArray().map((v) => +v.toFixed(1)) });
    }
    out.movement.high_speed = dives;
    // --- ground mode walk across the castle east cliff
    controls.mode = 'ground';
    controls.speed = 5;
    controls.setPose(-380, 0, 115, -Math.PI / 2, 0); // facing east from the honmaru
    keys.clear(); keys.add('KeyW');
    let maxDev = 0;
    for (let k = 0; k < 600; k++) {
      realUpdate(1 / 60);
      const p = r.camera.position;
      maxDev = Math.max(maxDev, Math.abs(p.y - hf.height(p.x, p.z) - 1.65));
    }
    out.movement.ground_mode = { walked_m: +(r.camera.position.x + 380).toFixed(2), eye_height_max_deviation_m: +maxDev.toFixed(4) };
    keys.clear();
    controls.update = realUpdate;
    controls.mode = 'fly';
    return out;
  });

  // --- orthographic top view of the reference image frame
  await page.setViewportSize({ width: 759, height: 792 });
  await page.evaluate(async () => {
    const a = window.__app;
    const { THREE, r, meta, ui } = a;
    for (const id of ['hud', 'panel', 'legend', 'start-hint', 'toast']) document.getElementById(id).style.display = 'none';
    ui.set('buildings', false);
    ui.set('roads', false);
    ui.set('hours', 12);
    // flat blue water so validate_data.py can find the river by colour (after any lighting update)
    a.layers.water.setStyle(false, new THREE.Vector3(0, 1, 0));
    const f = meta.image_frame_world;
    const x0 = (f[0][0] + f[3][0]) / 2, x1 = (f[1][0] + f[2][0]) / 2;
    const z0 = (f[0][1] + f[1][1]) / 2, z1 = (f[2][1] + f[3][1]) / 2;
    const cam = new THREE.OrthographicCamera(x0, x1, -z0, -z1, 1, 3000);
    cam.position.set(0, 1500, 0);
    cam.up.set(0, 0, -1);
    cam.lookAt(0, 0, 0);
    cam.updateMatrixWorld();
    // OrthographicCamera left/right/top/bottom are in camera space: x = east, y = north
    cam.left = x0; cam.right = x1; cam.top = -z0; cam.bottom = -z1;
    cam.updateProjectionMatrix();
    r.render = () => r.renderer.render(r.scene, cam);
    r.renderer.setPixelRatio(1);
    r.renderer.setSize(759, 792);
    await new Promise((res) => requestAnimationFrame(() => requestAnimationFrame(res)));
  });
  await page.screenshot({ path: path.join(OUT, 'ortho_render.png') });

  const report = { url, load_ms_swiftshader: loadMs, transferred_bytes: transferred, console_errors: errors, ...result,
    note: 'SwiftShader (CPU) rendering in CI: frame rate is not representative; triangle/draw-call counts are.' };
  fs.writeFileSync(path.join(OUT, 'browser_check.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  await browser.close();
})();
