// BoneSim アプリ本体：描画・画面の切替（カメラ／模型）・表示オプション・骨のタップ選択
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { createRig } from '../rig/anatomicalRig.js';
import { createSimulator } from './simulator.js';
import { createCameraMode } from './cameraMode.js';
import { VIEWS, jointNameJa } from './labels.js';

const $ = (id) => document.getElementById(id);
const viewport = $('viewport'), canvas = $('gl');

// ---------------- renderer / scene ----------------
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setClearColor(0x000000, 0);
const scene = new THREE.Scene(); let cam = null, mode = 'cam';
scene.add(new THREE.HemisphereLight(0xdfe9ff, 0x2a2016, 1.3));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(1.5, 3, 2.5); scene.add(sun);
const rim = new THREE.DirectionalLight(0x9fc4ff, 0.8); rim.position.set(-2, 1.5, -2.5); scene.add(rim);
const floor = new THREE.Mesh(new THREE.RingGeometry(0.02, 0.55, 64), new THREE.MeshBasicMaterial({ color: 0x5cc8ff, transparent: true, opacity: 0.08, side: THREE.DoubleSide, depthWrite: false }));
floor.rotation.x = -Math.PI / 2; floor.position.set(0, 0, 0.06); scene.add(floor);

const camera = new THREE.PerspectiveCamera(35, 1, 0.02, 50);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true; controls.dampingFactor = 0.12; controls.minDistance = 0.15; controls.maxDistance = 8;
controls.target.set(...VIEWS.front.target); camera.position.set(...VIEWS.front.pos);

let viewTween = null;
function setView(id, instant = false) {
  const v = VIEWS[id]; if (!v) return;
  const from = { p: camera.position.clone(), t: controls.target.clone() };
  const to = { p: new THREE.Vector3(...v.pos), t: new THREE.Vector3(...v.target) };
  // narrow / portrait screens: step back so the same width stays in view
  const k = Math.max(1, 1 / Math.max(0.3, camera.aspect));
  to.p.sub(to.t).multiplyScalar(k).add(to.t);
  if (instant) { camera.position.copy(to.p); controls.target.copy(to.t); controls.update(); return; }
  viewTween = { from, to, t: 0 };
}
function stepTween(dt) {
  if (!viewTween) return;
  viewTween.t = Math.min(1, viewTween.t + dt / 0.7);
  const u = viewTween.t * viewTween.t * (3 - 2 * viewTween.t);
  camera.position.lerpVectors(viewTween.from.p, viewTween.to.p, u);
  controls.target.lerpVectors(viewTween.from.t, viewTween.to.t, u);
  if (viewTween.t >= 1) viewTween = null;
}

function resize() {
  const w = viewport.clientWidth, h = viewport.clientHeight; if (!w || !h) return;
  // camera screen: at most ≈ 1.1 megapixels for the bones, the GPU is needed for recognition
  const dpr = window.devicePixelRatio || 1; renderer.setPixelRatio(mode === 'cam' ? Math.min(dpr, 2, Math.max(1, Math.sqrt(1.1e6 / (w * h)))) : Math.min(dpr, 2));
  renderer.setSize(w, h, false);
  camera.aspect = w / h; camera.updateProjectionMatrix(); cam?.invalidate();
}
new ResizeObserver(resize).observe(viewport);
resize();

// ---------------- UI helpers ----------------
const teach = $('teach');
const sheet = $('sheet');
$('openSheet').addEventListener('click', () => sheet.showModal());
$('closeSheet').addEventListener('click', () => sheet.close());
for (const d of [sheet, $('review')]) d.addEventListener('click', (e) => { if (e.target === d) d.close(); }); // tap beside it
const ui = {
  closeSheet() { if (sheet.open) sheet.close(); },
  setTeach(html) { if (html) { teach.innerHTML = html; teach.hidden = false; } else teach.hidden = true; },
  setView, $,
};

// ---------------- rig ----------------
let rig;
try {
  rig = await createRig({ scene, glbUrl: './assets/skeleton.glb', rigUrl: './assets/rig.json' });
} catch (e) {
  $('loading').textContent = `骨格モデルの読み込みに失敗しました：${e.message}（start.bat などでローカルサーバーから開いてください）`;
  throw e;
}
$('loading').remove();
const pelvisCenter = new THREE.Vector3(...rig.rigData.pelvisCenter);

// ---------------- display options ----------------
let styleKey = 'xray';
function applyStyle() {
  if (styleKey === 'skin') { rig.setStyle('bone'); rig.setSkin(0.6); }
  else { rig.setStyle(styleKey); rig.setSkin(0); }
  document.querySelectorAll('#styleSeg button').forEach((b) => b.classList.toggle('active', b.dataset.style === styleKey));
  $('styleName').textContent = styleKey === 'bone' ? '骨' : 'X線風';
  cam?.invalidate();
}
document.querySelectorAll('#styleSeg button').forEach((b) => b.addEventListener('click', () => { styleKey = b.dataset.style; applyStyle(); }));
$('styleToggle').addEventListener('click', () => { styleKey = styleKey === 'bone' ? 'xray' : 'bone'; applyStyle(); });
applyStyle();
// film-like inversion: render on an opaque black background, then CSS-invert the canvas
$('invert').addEventListener('change', (e) => { viewport.classList.toggle('invert', e.target.checked); renderer.setClearColor(0x05080c, e.target.checked ? 1 : 0); });
$('showAxes').addEventListener('change', (e) => rig.showAxes(e.target.checked));
$('showLandmarks').addEventListener('change', (e) => rig.showLandmarks(e.target.checked));
$('autoER').addEventListener('change', (e) => rig.setAutoHumeralRotation(e.target.checked));
const vb = $('viewButtons');
for (const [id, v] of Object.entries(VIEWS)) {
  if (v.hidden) continue;
  const b = document.createElement('button'); b.textContent = v.label; b.addEventListener('click', () => setView(id)); vb.appendChild(b);
}

// panel collapse (mobile)
$('panelToggle').addEventListener('click', () => {
  const open = $('panel').classList.toggle('collapsed') === false;
  $('panelToggle').textContent = open ? '操作を隠す' : '操作を出す'; $('panelToggle').setAttribute('aria-expanded', open);
});

// ---------------- picking ----------------
const raycaster = new THREE.Raycaster(); const ndc = new THREE.Vector2();
let downXY = null;
canvas.addEventListener('pointerdown', (e) => { downXY = [e.clientX, e.clientY]; });
canvas.addEventListener('pointerup', (e) => {
  if (!downXY || Math.hypot(e.clientX - downXY[0], e.clientY - downXY[1]) > 6) return;
  const pc = mode === 'sim' ? { camera, rect: canvas.getBoundingClientRect() } : cam.pickCamera(e);
  if (!pc) return;
  const r = pc.rect;
  ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, pc.camera);
  const hit = raycaster.intersectObjects(rig.pickables().filter((m) => m.visible), false)[0];
  showPick(hit ? hit.object.userData.nodeName : null);
});
function showPick(nodeName) {
  const info = rig.highlight(nodeName); const box = $('pickInfo'); cam?.invalidate();
  if (!info) { box.hidden = true; return; }
  box.innerHTML = `<button class="close" aria-label="閉じる">×</button><b>${info.nameJa || info.nodeName}</b><br>
    <span class="hint">${info.nameEn || ''}</span><br>この骨を動かす関節：${jointNameJa(info.joint)}`;
  box.hidden = false;
  box.querySelector('.close').addEventListener('click', () => showPick(null));
}

// ---------------- modes ----------------
const sim = createSimulator({ rig, ui });
cam = createCameraMode({ renderer, scene, rig, viewport, video: $('video'), simCamera: camera, ui });
let entered = false;
function setMode(m) {
  if (m === mode && entered) return;
  const prev = entered; entered = true; mode = m; showPick(null); ui.closeSheet(); document.body.dataset.mode = m; floor.visible = m === 'sim';
  if (m === 'cam') { if (prev) sim.exit(); if (styleKey === 'skin') { styleKey = 'xray'; applyStyle(); } $('invert').checked = false; $('invert').dispatchEvent(new Event('change')); resize(); cam.enter(); }
  else { cam.exit(); sim.enter(); resize(); setView('front', true); }
}
$('toSim').addEventListener('click', () => setMode('sim'));
$('toCam').addEventListener('click', () => setMode('cam'));
setMode('cam');

// ---------------- loop ----------------
let last = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (mode === 'sim') {
    stepTween(dt); controls.update(); sim.update(dt);
    rig.root.matrixAutoUpdate = true; rig.root.position.copy(pelvisCenter); rig.root.quaternion.identity();
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, viewport.clientWidth, viewport.clientHeight);
    renderer.render(scene, camera);
  } else {
    controls.update();
    cam.render(dt);
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// test / debugging hook (used by the headless smoke test)
window.bonesim = { THREE, rig, sim, cam, setView, setMode, setStyle: (s) => { styleKey = s; applyStyle(); }, camera, controls, showPick };
