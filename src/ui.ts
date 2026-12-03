import type { Metadata, Place } from './assets';
import { assetUrl } from './assets';
import { SPEED_MAX, SPEED_MIN, SPEED_PRESETS } from './controls';
import { formatHours } from './sun';

export type DisplayMode = 'normal' | 'real' | 'landcover' | 'model' | 'elevation' | 'slope' | 'contour';

export interface Settings {
  speed: number;
  drawDistance: number;
  resolution: number;
  quality: string;
  buildings: boolean;
  roads: boolean;
  water: boolean;
  contours: boolean;
  contourInterval: number;
  mode: DisplayMode;
  /** local date (JST) 'YYYY-MM-DD' and time (h) of the sun */
  date: string;
  hours: number;
  shadows: boolean;
}

export type TimePreset = 'rise' | 'noon' | 'golden' | 'set' | 'now';

export interface HudData {
  lon: number;
  lat: number;
  camY: number;
  ground: number;
  overWater: boolean;
  speed: number;
  mode: string;
  fps: number;
  triangles: number;
  calls: number;
  sun?: string;
}

type Listener = (s: Settings, changed: keyof Settings) => void;

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document): T => root.querySelector(sel) as T;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, html = ''): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (html) e.innerHTML = html;
  return e;
}

const MODE_LABELS: [DisplayMode, string][] = [
  ['normal', '通常'],
  ['real', '写実'],
  ['landcover', '土地被覆'],
  ['model', '地形模型'],
  ['elevation', '標高'],
  ['slope', '傾斜'],
  ['contour', '等高線'],
];

export class UI {
  readonly settings: Settings;
  private listeners: Listener[] = [];
  private hudEls: Record<string, HTMLElement> = {};
  private minimapCanvas!: HTMLCanvasElement;
  private minimapImg: HTMLImageElement | null = null;
  onPlace?: (p: Place) => void;
  onTeleportLonLat?: (lon: number, lat: number) => void;
  onMinimapClick?: (x: number, z: number) => void;
  onTimePreset?: (kind: TimePreset) => void;
  onSunsetView?: () => void;

  constructor(readonly meta: Metadata, initial: Settings) {
    this.settings = { ...initial };
    this.buildHud();
    this.buildPanel();
    this.buildLegend();
    this.buildMinimap();
    this.updateLegend();
  }

  on(fn: Listener): void {
    this.listeners.push(fn);
  }

  set<K extends keyof Settings>(key: K, value: Settings[K], silent = false): void {
    this.settings[key] = value;
    this.syncInputs();
    if (!silent) for (const l of this.listeners) l(this.settings, key);
    if (key === 'mode' || key === 'contours' || key === 'contourInterval') this.updateLegend();
  }

  // ------------------------------------------------------------------ HUD
  private buildHud(): void {
    const hud = $('#hud');
    const rows: [string, string][] = [
      ['pos', '現在地'], ['sun', '時刻・太陽'], ['camY', 'カメラ標高'], ['ground', '地表標高'], ['agl', '対地高度'],
      ['speed', '移動速度'], ['mode', '移動モード'], ['fps', 'FPS'], ['tris', '三角形'], ['calls', '描画コール'],
    ];
    for (const [k, label] of rows) {
      const r = el('div', { class: 'hud-row' }, `<span class="k">${label}</span><span class="v" id="hud-${k}">-</span>`);
      hud.appendChild(r);
      this.hudEls[k] = $(`#hud-${k}`, r);
    }
  }

  updateHud(d: HudData): void {
    const h = this.hudEls;
    h.pos.textContent = `${d.lat.toFixed(6)}°N ${d.lon.toFixed(6)}°E`;
    h.camY.textContent = `${d.camY.toFixed(1)} m`;
    h.ground.textContent = `${d.ground.toFixed(1)} m${d.overWater ? '（水面）' : ''}`;
    h.agl.textContent = `${(d.camY - d.ground).toFixed(1)} m`;
    h.speed.textContent = `${d.speed.toFixed(d.speed < 10 ? 1 : 0)} m/s`;
    h.mode.textContent = d.mode;
    h.fps.textContent = d.fps.toFixed(0);
    h.tris.textContent = d.triangles.toLocaleString('ja-JP');
    h.calls.textContent = String(d.calls);
    h.sun.textContent = d.sun ?? '-';
  }

  // ------------------------------------------------------------------ settings panel
  private buildPanel(): void {
    const p = $('#panel-body');
    const qualityOpts = Object.entries(this.meta.terrain)
      .map(([k, v]) => `<option value="${k}">${k === 'high' ? '高精度' : '軽量'}（${(v.triangles / 1000).toFixed(0)}k△, 誤差≤${v.tolerance_m}m）</option>`)
      .join('');
    p.innerHTML = `
      <section>
        <h3>表示モード</h3>
        <div class="seg" id="mode-seg">${MODE_LABELS.map(([k, l]) => `<button data-mode="${k}">${l}</button>`).join('')}</div>
        <label class="chk"><input type="checkbox" id="s-buildings"> 建物</label>
        <label class="chk"><input type="checkbox" id="s-roads"> 道路・橋梁</label>
        <label class="chk"><input type="checkbox" id="s-water"> 河川</label>
        <label class="chk"><input type="checkbox" id="s-contours"> 等高線
          <select id="s-interval"><option value="5">5 m</option><option value="10">10 m</option><option value="20">20 m</option></select></label>
      </section>
      <section>
        <h3>時刻・太陽（仙台）</h3>
        <div class="time-row"><input type="date" id="s-date"><span id="v-time"></span></div>
        <input type="range" id="s-time" min="0" max="1440" step="5" aria-label="時刻">
        <div class="presets tp">
          <button data-t="rise">朝日</button><button data-t="noon">正午</button><button data-t="golden">夕日</button><button data-t="set">日没</button><button data-t="now">現在</button>
        </div>
        <button id="sunset-view" class="wide">夕日を見る（大橋から青葉山）</button>
        <label class="chk"><input type="checkbox" id="s-shadows"> 地形の影</label>
        <div class="note" id="time-note">時刻・太陽は「通常」「写実」モードで反映されます</div>
      </section>
      <section>
        <h3>移動</h3>
        <label class="rng">移動速度 <span id="v-speed"></span>
          <input type="range" id="s-speed" min="0" max="1000" step="1"></label>
        <div class="presets">${SPEED_PRESETS.map((p, i) => `<button data-speed="${p.speed}" title="キー ${i + 1}">${p.label}<small>${p.speed}</small></button>`).join('')}</div>
      </section>
      <section>
        <h3>描画</h3>
        <label class="rng">描画距離 <span id="v-dist"></span>
          <input type="range" id="s-dist" min="500" max="6000" step="100"></label>
        <label class="sel">描画解像度
          <select id="s-res"><option value="0.5">50%</option><option value="0.75">75%</option><option value="1">100%</option></select></label>
        <label class="sel">地形品質 <select id="s-quality">${qualityOpts}</select></label>
      </section>
      <section>
        <h3>地点移動</h3>
        <div class="places" id="places"></div>
        <form id="ll-form" class="ll"><input id="ll-input" placeholder="緯度, 経度（例 38.2533, 140.8568）"><button>移動</button></form>
      </section>`;

    $('#mode-seg').addEventListener('click', (ev) => {
      const b = (ev.target as HTMLElement).closest('button');
      if (b) this.set('mode', b.dataset.mode as DisplayMode);
    });
    const bindChk = (id: string, key: 'buildings' | 'roads' | 'water' | 'contours') =>
      $<HTMLInputElement>(id).addEventListener('change', (ev) => this.set(key, (ev.target as HTMLInputElement).checked));
    bindChk('#s-buildings', 'buildings');
    bindChk('#s-roads', 'roads');
    bindChk('#s-water', 'water');
    bindChk('#s-contours', 'contours');
    $<HTMLSelectElement>('#s-interval').addEventListener('change', (ev) => this.set('contourInterval', Number((ev.target as HTMLSelectElement).value)));
    $<HTMLInputElement>('#s-speed').addEventListener('input', (ev) => this.set('speed', sliderToSpeed(Number((ev.target as HTMLInputElement).value))));
    $('.presets', p).addEventListener('click', (ev) => {
      const b = (ev.target as HTMLElement).closest('button');
      if (b) this.set('speed', Number(b.dataset.speed));
    });
    $<HTMLInputElement>('#s-dist').addEventListener('input', (ev) => this.set('drawDistance', Number((ev.target as HTMLInputElement).value)));
    $<HTMLSelectElement>('#s-res').addEventListener('change', (ev) => this.set('resolution', Number((ev.target as HTMLSelectElement).value)));
    $<HTMLSelectElement>('#s-quality').addEventListener('change', (ev) => this.set('quality', (ev.target as HTMLSelectElement).value));
    $<HTMLInputElement>('#s-date').addEventListener('change', (ev) => {
      const v = (ev.target as HTMLInputElement).value;
      if (/^\d{4}-\d{2}-\d{2}$/.test(v)) this.set('date', v);
    });
    $<HTMLInputElement>('#s-time').addEventListener('input', (ev) => this.set('hours', Number((ev.target as HTMLInputElement).value) / 60));
    $('.tp', p).addEventListener('click', (ev) => {
      const b = (ev.target as HTMLElement).closest('button');
      if (b) this.onTimePreset?.(b.dataset.t as TimePreset);
    });
    $('#sunset-view').addEventListener('click', () => this.onSunsetView?.());
    $<HTMLInputElement>('#s-shadows').addEventListener('change', (ev) => this.set('shadows', (ev.target as HTMLInputElement).checked));

    const places = $('#places');
    for (const pl of [...this.meta.places]) {
      const b = el('button', {}, pl.name);
      b.addEventListener('click', () => this.onPlace?.(pl));
      places.appendChild(b);
    }
    $('#ll-form').addEventListener('submit', (ev) => {
      ev.preventDefault();
      const m = $<HTMLInputElement>('#ll-input').value.match(/(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)/);
      if (!m) return;
      let a = Number(m[1]);
      let b = Number(m[2]);
      if (a > 90) [a, b] = [b, a]; // accept "lon, lat" too
      this.onTeleportLonLat?.(b, a);
    });

    $('#panel-toggle').addEventListener('click', () => document.body.classList.toggle('panel-hidden'));
    $('#help-toggle').addEventListener('click', () => document.body.classList.toggle('help-open'));
    this.syncInputs();
  }

  private syncInputs(): void {
    const s = this.settings;
    for (const b of document.querySelectorAll<HTMLButtonElement>('#mode-seg button')) b.classList.toggle('on', b.dataset.mode === s.mode);
    const forcedHidden = s.mode === 'model' || s.mode === 'contour';
    $<HTMLInputElement>('#s-buildings').checked = s.buildings;
    $<HTMLInputElement>('#s-roads').checked = s.roads;
    $<HTMLInputElement>('#s-buildings').disabled = forcedHidden;
    $<HTMLInputElement>('#s-roads').disabled = forcedHidden;
    $<HTMLInputElement>('#s-water').checked = s.water;
    $<HTMLInputElement>('#s-contours').checked = s.contours || s.mode === 'contour';
    $<HTMLInputElement>('#s-contours').disabled = s.mode === 'contour';
    $<HTMLSelectElement>('#s-interval').value = String(s.contourInterval);
    $<HTMLInputElement>('#s-speed').value = String(speedToSlider(s.speed));
    $('#v-speed').textContent = `${s.speed < 10 ? s.speed.toFixed(1) : s.speed.toFixed(0)} m/s`;
    for (const b of document.querySelectorAll<HTMLButtonElement>('.presets button'))
      b.classList.toggle('on', Math.abs(Number(b.dataset.speed) - s.speed) < 0.01);
    $<HTMLInputElement>('#s-dist').value = String(s.drawDistance);
    $('#v-dist').textContent = `${(s.drawDistance / 1000).toFixed(1)} km`;
    $<HTMLSelectElement>('#s-res').value = String(s.resolution);
    $<HTMLSelectElement>('#s-quality').value = s.quality;
    $<HTMLInputElement>('#s-date').value = s.date;
    $<HTMLInputElement>('#s-time').value = String(Math.round(s.hours * 60));
    $('#v-time').textContent = formatHours(s.hours);
    $<HTMLInputElement>('#s-shadows').checked = s.shadows;
    $('#time-note').style.display = s.mode === 'normal' || s.mode === 'real' ? 'none' : '';
  }

  // ------------------------------------------------------------------ legend
  private buildLegend(): void {
    $('#legend').innerHTML = '';
  }

  private updateLegend(): void {
    const s = this.settings;
    const lg = $('#legend');
    const e = this.meta.elevation;
    let html = '';
    if (s.mode === 'elevation') {
      html = `<div class="lg-title">標高 (m, T.P.)</div><div class="lg-ramp"></div>
        <div class="lg-scale"><span>${e.min.toFixed(0)}</span><span>${((e.min + e.max) / 2).toFixed(0)}</span><span>${e.max.toFixed(0)}</span></div>`;
    } else if (s.mode === 'slope') {
      const cls: [string, string][] = [['#c7e6b8', '0–5°'], ['#faed8c', '5–15°'], ['#fab359', '15–30°'], ['#e3543d', '30–45°'], ['#731f4d', '45°以上']];
      html = `<div class="lg-title">傾斜角</div>${cls.map(([c, l]) => `<div class="lg-item"><i style="background:${c}"></i>${l}</div>`).join('')}`;
    } else if (s.mode === 'normal' || s.mode === 'real') {
      const items: [string, string][] = [['#4f6a3c', '航空写真（国土地理院）'], ['#8f877a', '石垣（仙台城・瑞鳳殿）'],
        ['#b8a57f', '露岩の崖（砂岩・泥岩互層）'], ['#a6a49e', '擁壁']];
      if (s.mode === 'real') items.push(['#3e5a2e', '樹木（樹高: Meta 樹冠高 1 m、位置・色: 航空写真）']);
      html = `<div class="lg-title">地表</div>${items.map(([c, l]) => `<div class="lg-item"><i style="background:${c}"></i>${l}</div>`).join('')}
        <div class="lg-note">地層の縞は地質図の岩相に基づく表現で、層の位置・厚さは実測ではありません。露出は傾斜で決まり、およそ36°未満では見えず、64°以上でほぼ全面に出ます</div>`;
    } else if (s.mode === 'landcover') {
      const lc = this.meta.landcover?.classes ?? {};
      html = `<div class="lg-title">地表区分</div>${Object.entries(lc).map(([c, l]) => `<div class="lg-item"><i style="background:${c}"></i>${l}</div>`).join('')}`;
    }
    if (s.contours || s.mode === 'contour') html += `<div class="lg-note">等高線 ${s.contourInterval} m 間隔（太線 ${s.contourInterval * 5} m）</div>`;
    lg.innerHTML = html;
    lg.style.display = html ? '' : 'none';
  }

  // ------------------------------------------------------------------ minimap
  private buildMinimap(): void {
    const mm = this.meta.minimap;
    const wrap = $('#minimap');
    if (!mm) {
      wrap.style.display = 'none';
      return;
    }
    this.minimapCanvas = el('canvas', { width: '220', height: '230' });
    wrap.appendChild(this.minimapCanvas);
    const img = new Image();
    img.onload = () => {
      this.minimapImg = img;
    };
    img.src = assetUrl(mm.file);
    this.minimapCanvas.addEventListener('click', (ev) => {
      const r = this.minimapCanvas.getBoundingClientRect();
      const u = (ev.clientX - r.left) / r.width;
      const v = (ev.clientY - r.top) / r.height;
      this.onMinimapClick?.(mm.x0 + u * mm.width, mm.z0 + v * mm.height);
    });
  }

  drawMinimap(x: number, z: number, yaw: number): void {
    const mm = this.meta.minimap;
    if (!mm || !this.minimapCanvas) return;
    const c = this.minimapCanvas;
    const g = c.getContext('2d')!;
    g.clearRect(0, 0, c.width, c.height);
    if (this.minimapImg) g.drawImage(this.minimapImg, 0, 0, c.width, c.height);
    // target image frame
    g.strokeStyle = 'rgba(200,40,40,0.8)';
    g.lineWidth = 1;
    g.beginPath();
    this.meta.image_frame_world.forEach((p, i) => {
      const px = ((p[0] - mm.x0) / mm.width) * c.width;
      const py = ((p[1] - mm.z0) / mm.height) * c.height;
      if (i === 0) g.moveTo(px, py);
      else g.lineTo(px, py);
    });
    g.closePath();
    g.stroke();
    const px = ((x - mm.x0) / mm.width) * c.width;
    const py = ((z - mm.z0) / mm.height) * c.height;
    const dx = -Math.sin(yaw);
    const dz = -Math.cos(yaw);
    g.save();
    g.translate(Math.min(Math.max(px, 4), c.width - 4), Math.min(Math.max(py, 4), c.height - 4));
    g.rotate(Math.atan2(dz, dx));
    g.fillStyle = 'rgba(20,90,220,0.25)';
    g.beginPath();
    g.moveTo(0, 0);
    g.arc(0, 0, 30, -0.55, 0.55);
    g.closePath();
    g.fill();
    g.fillStyle = '#1456d6';
    g.strokeStyle = '#fff';
    g.lineWidth = 1.5;
    g.beginPath();
    g.moveTo(8, 0);
    g.lineTo(-5, -5);
    g.lineTo(-2, 0);
    g.lineTo(-5, 5);
    g.closePath();
    g.fill();
    g.stroke();
    g.restore();
  }

  setLoading(text: string | null, frac = 0): void {
    const l = $('#loading');
    if (text === null) {
      l.classList.add('done');
      return;
    }
    $('#loading-text').textContent = text;
    $<HTMLElement>('#loading-bar').style.width = `${Math.round(frac * 100)}%`;
  }

  setLocked(locked: boolean): void {
    document.body.classList.toggle('locked', locked);
  }

  toast(msg: string): void {
    const t = $('#toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout((t as unknown as { _h: number })._h);
    (t as unknown as { _h: number })._h = window.setTimeout(() => t.classList.remove('show'), 1600);
  }
}

// logarithmic slider mapping 1..200 m/s
function sliderToSpeed(v: number): number {
  const s = SPEED_MIN * Math.pow(SPEED_MAX / SPEED_MIN, v / 1000);
  return s < 10 ? Math.round(s * 10) / 10 : Math.round(s);
}
function speedToSlider(s: number): number {
  return Math.round((Math.log(s / SPEED_MIN) / Math.log(SPEED_MAX / SPEED_MIN)) * 1000);
}
