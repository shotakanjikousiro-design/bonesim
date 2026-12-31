// =====================================================================
//  cameraMode.js — the camera screen: camera / video file / demo → tracker.js → overlay.js →
//  bones on the picture, plus everything around them (light field, shade, coach, still capture).
//
//  Picture layers, bottom to top (all share the rectangle computed in layout()):
//    camFrame  the analysed video frame (not the live <video>, which would be ahead of the bones)
//    shade     dark body silhouette (viewfinder.js)
//    gl        the skeleton, perspective camera with the tracker's field of view
//    field     light-field frame with the R / L markers and the name of what is recognised
//  Mirror display flips camFrame and shade with CSS and the skeleton with a reflected root matrix.
//  WebGL only draws when there is something new, so the GPU is free for the tracking models.
// =====================================================================
import * as THREE from 'three';
import { DEFAULT_DIMS } from '../shared/conventions.js';
import { createOverlay } from './overlay.js';
import { drawShade, fieldOf, describe, coach } from './viewfinder.js';

const CAL_KEY = 'bonesim.calibration.v1', UI_KEY = 'bonesim.ui.v2';
const HOLD_MS = 300; // a body lost for a moment keeps its last pose instead of blinking
const load = (k) => { try { return JSON.parse(localStorage.getItem(k) || 'null'); } catch { return null; } };
const save = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } };

export function createCameraMode({ renderer, scene, rig, viewport, video, simCamera, ui }) {
  const $ = ui.$;
  const pelvisCenter = new THREE.Vector3(...rig.rigData.pelvisCenter);
  const persp = new THREE.PerspectiveCamera(55, 4 / 3, 0.01, 100);
  const introCam = new THREE.PerspectiveCamera(24, 1, 0.1, 50);
  const overlay = createOverlay({ rig });
  const demoCanvas = $('demo2d'), frameCanvas = $('camFrame'), shadeCanvas = $('shade'), field = $('field');
  const BUILD = '2026-12-31.3'; // shown in the settings: tells which version a device is really running
  const prefs = { mix: 70, part: 'auto', ...load(UI_KEY) }; prefs.part = 'auto'; // a part chosen yesterday would puzzle today

  let view = { mode: 'none' }, last = null, lastGood = -1e9, lostSince = 0;
  let active = false, tracker = null, stream = null, facing = 'user', starting = false, resume = false;
  let fileUrl = null, demo = null, side3D = false, mirror = true, dirty = true, luma = 128, frames = 0, wakeLock = null;
  let said = '', sayT = 0, box = null, boxT = 0, introT = 0;
  const rects = { video: null, view3D: null, key: '' };
  const running = () => stream || fileUrl || demo;
  const setState = (s) => { document.body.dataset.state = s; dirty = true; };
  const busy = (m) => { $('busy').hidden = !m; $('busyText').textContent = m || ''; };

  // ---------- controls ----------
  $('introStart').addEventListener('click', () => { $('camSource').value = 'camera'; start(); });
  $('introFile').addEventListener('click', () => $('camFile').click());
  $('introDemo').addEventListener('click', () => { $('camSource').value = 'demo'; startDemo(); });
  $('camStart').addEventListener('click', () => {
    const src = $('camSource').value; ui.closeSheet();
    if (src === 'demo') startDemo(); else if (src === 'file') $('camFile').click(); else start();
  });
  $('camFile').addEventListener('change', (e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) { $('camSource').value = 'file'; ui.closeSheet(); start(f); } });
  $('camStop').addEventListener('click', () => { ui.closeSheet(); stop(); });
  $('camCalib').addEventListener('click', () => { ui.closeSheet(); calibrate(); });
  $('camFlip').addEventListener('click', async () => {
    if (!stream) return;
    facing = facing === 'user' ? 'environment' : 'user'; setMirror(facing === 'user');
    try { await openStream(); overlay.reset(); } catch (e) { fail('カメラを切り替えられませんでした', e); }
  });
  $('camMirror').addEventListener('change', (e) => setMirror(e.target.checked));
  $('camSide3D').addEventListener('change', (e) => { side3D = e.target.checked; dirty = true; if (side3D) ui.setView('front', true); });
  $('camHands').addEventListener('change', (e) => tracker?.setOptions({ hands: e.target.checked }));
  $('camFace').addEventListener('change', (e) => tracker?.setOptions({ face: e.target.checked }));
  $('camFade').addEventListener('change', (e) => { if (!e.target.checked) rig.setConfidence(null); dirty = true; });
  $('camModel').addEventListener('change', (e) => { busy('認識モデルを切り替え中…'); tracker?.setOptions({ modelVariant: e.target.value }).catch((err) => fail('認識モデルを切り替えられませんでした', err)).finally(() => busy('')); if (!tracker) busy(''); });
  $('mix').value = prefs.mix; $('mix').addEventListener('input', (e) => { prefs.mix = Number(e.target.value); save(UI_KEY, prefs); applyMix(); });
  const partButtons = [...document.querySelectorAll('#parts button')];
  function setPart(p) {
    prefs.part = p; save(UI_KEY, prefs); partButtons.forEach((b) => b.setAttribute('aria-checked', String(b.dataset.part === p)));
    tracker?.setOptions({ part: p }); overlay.reset(); lostSince = performance.now(); say('');
  }
  partButtons.forEach((b) => b.addEventListener('click', () => setPart(b.dataset.part)));
  // an arm or a leg alone does not always show which side it is: tapping the marker swaps R and L
  for (const id of ['markL', 'markR']) $(id).addEventListener('click', () => { const L = last?.limbs?.find((q) => q.rank === 0); if (L) tracker?.setLimbSide(L.side === 'left' ? 'right' : 'left'); });
  $('shutter').addEventListener('click', capture);
  $('reviewClose').addEventListener('click', () => $('review').close());
  $('review').addEventListener('close', () => { URL.revokeObjectURL($('reviewImg').src); $('reviewImg').removeAttribute('src'); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden && stream) { video.play().catch(() => {}); keepAwake(true); } });

  function setMirror(m) { mirror = m; $('camMirror').checked = m; for (const c of [video, demoCanvas, frameCanvas, shadeCanvas]) c.classList.toggle('mirror', m); dirty = true; }
  /** one slider from plain video to bones only: darkens the body, dims the surroundings a little, fades the bones in */
  function applyMix() {
    const t = running() ? prefs.mix / 100 : 1;
    shadeCanvas.style.opacity = (0.95 * t).toFixed(3); frameCanvas.style.filter = `brightness(${(1 - 0.35 * t).toFixed(3)})`;
    renderer.domElement.style.opacity = running() ? Math.min(1, 1.6 * t).toFixed(3) : 1;
  }
  setMirror(true); setPart(prefs.part); applyMix(); showCalibInfo(load(CAL_KEY));

  function showCalibInfo(c) {
    $('camCalibInfo').textContent = c?.dims
      ? `測定済み：推定身長 約${(c.height * 100).toFixed(0)} cm（上腕 ${(c.dims.upperArm * 100).toFixed(0)} cm、前腕 ${(c.dims.forearm * 100).toFixed(0)} cm、大腿 ${(c.dims.thigh * 100).toFixed(0)} cm）` : 'まだ測っていません（自動で合わせます）';
  }
  function fail(what, e) { console.warn(e); busy(''); alertBox(`${what}<br><small>${e?.message || e}</small>`); }
  function alertBox(html, ms = 5000) { const cd = $('countdown'); cd.innerHTML = `<span style="font-size:1.1rem">${html}</span>`; cd.hidden = false; setTimeout(() => { cd.hidden = true; }, ms); }

  // ---------- sources ----------
  async function keepAwake(on) { try { if (on) wakeLock = await navigator.wakeLock?.request('screen'); else { await wakeLock?.release(); wakeLock = null; } } catch { /* not supported */ } }
  function closeFile() { if (!fileUrl) return; video.pause(); video.removeAttribute('src'); video.load(); URL.revokeObjectURL(fileUrl); fileUrl = null; video.loop = false; }
  function closeStream() { stream?.getTracks().forEach((t) => t.stop()); stream = null; video.srcObject = null; }
  async function openFile(file) {
    closeStream(); closeFile(); fileUrl = URL.createObjectURL(file);
    video.muted = true; video.playsInline = true; video.loop = true; video.src = fileUrl; setMirror(false);
    await video.play();
  }
  async function openStream() {
    closeFile(); closeStream();
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('この開き方ではカメラを使えません（https:// のページで開いてください）');
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } } });
    video.srcObject = stream; await video.play();
  }
  async function start(file) {
    if (starting) return; starting = true; stopDemo(); setState('loading');
    try {
      busy(file ? '動画を開いています…' : 'カメラを開いています…');
      if (file) await openFile(file); else { setMirror(facing === 'user'); await openStream(); }
      video.style.display = 'block';
      if (!tracker) {
        busy('認識モデルを読み込み中…（初回だけ時間がかかります）');
        const { createTracker } = await import('../tracking/tracker.js');
        tracker = await createTracker({ video, onResult,
          options: { modelVariant: $('camModel').value, part: prefs.part, hands: $('camHands').checked, face: $('camFace').checked, useFace: $('camFace').checked, frameCanvas, onStatus: (m) => console.info('[tracker]', m) } });
        const c = load(CAL_KEY); if (c) tracker.setCalibration(c);
      }
      if (!active) { stop(); return; }
      overlay.reset(); overlay.setDims(tracker.pipeline.dims); lostSince = performance.now();
      tracker.start(); keepAwake(true); setState('live'); applyMix(); busy('');
    } catch (e) {
      stop();
      if (file) fail('動画を再生できませんでした。MP4（H.264）形式の動画で試してください', e);
      else if (e?.name === 'NotAllowedError') fail('カメラの使用が許可されていません。ブラウザの設定でこのページのカメラを許可してください', e);
      else fail('カメラを開始できませんでした。ほかのアプリがカメラを使っていないか確認してください', e);
    } finally { starting = false; }
  }
  function stop() {
    stopDemo(); tracker?.stop(); closeStream(); closeFile(); keepAwake(false);
    for (const c of [video, frameCanvas, shadeCanvas]) c.style.display = 'none';
    last = null; view = { mode: 'none' }; field.hidden = true; say(''); rig.setJaw(0); busy('');
    if (active) { setState('idle'); introPose(); } applyMix();
  }

  async function calibrate() {
    const src = demo ? demo.pipeline : (tracker && (stream || fileUrl) ? tracker : null);
    if (!src) { alertBox('先にカメラを開始してください'); return; }
    const cd = $('countdown');
    try {
      for (let i = 3; i > 0; i--) { cd.innerHTML = `${i}<small>正面を向き、腕を体から少し離して立ってください</small>`; cd.hidden = false; await new Promise((r) => setTimeout(r, 1000)); }
      cd.innerHTML = '<small>そのまま動かないでください</small>';
      const c = await src.calibrate({ durationMs: 2500 }); save(CAL_KEY, c); showCalibInfo(c);
      cd.innerHTML = '<small>体格に合わせました</small>'; await new Promise((r) => setTimeout(r, 1100));
    } catch (e) { cd.innerHTML = `<small>測れませんでした：${e.message || e}</small>`; await new Promise((r) => setTimeout(r, 2000)); } finally { cd.hidden = true; }
  }

  // ---------- demo source: synthetic MediaPipe-format frames (src/tracking/synth.js) ----------
  async function startDemo() {
    if (starting) return; tracker?.stop(); closeStream(); closeFile(); video.style.display = 'none'; frameCanvas.style.display = 'none';
    const [{ createPipeline }, { synthesizeFrame, makeRng }] = await Promise.all([import('../tracking/pipeline.js'), import('../tracking/synth.js')]);
    const c = load(CAL_KEY); const pipeline = createPipeline({}); if (c) pipeline.setCalibration(c);
    demo = { pipeline, synthesizeFrame, rng: makeRng(5), t0: performance.now(), lastT: 0, fps: 0 };
    overlay.reset(); overlay.setDims(pipeline.dims); demoCanvas.style.display = 'block'; setState('live'); applyMix();
  }
  function stopDemo() { if (!demo) return; demo = null; demoCanvas.style.display = 'none'; last = null; }
  /** demo motion: right shoulder abduction, left elbow + pronation, knee bend, grip */
  function demoPose(t) {
    const w = (p, ph = 0) => 0.5 - 0.5 * Math.cos(2 * Math.PI * (t / p) + ph);
    const f3 = () => ({ mcp: 70 * w(3), pip: 80 * w(3), dip: 50 * w(3) });
    const limb = (side) => ({
      shoulder: { elevation: side === 'right' ? 10 + 110 * w(6) : 20, plane: side === 'right' ? 0 : 30, axialRotation: 0 },
      elbow: { flexion: side === 'left' ? 20 + 100 * w(5) : 10 }, forearm: { pronation: side === 'left' ? -80 + 160 * w(4, 1) : -60 },
      wrist: { flexion: 0, ulnarDeviation: 0 },
      hip: { flexion: side === 'left' ? 40 * w(7) : 0, abduction: 5, axialRotation: 0 }, knee: { flexion: side === 'left' ? 70 * w(7) : 0 },
      ankle: { dorsiflexion: 0, inversion: 0 },
      fingers: { thumb: { cmcFlexion: 10, cmcAbduction: 20, mcp: 20 * w(3), ip: 30 * w(3) }, index: f3(), middle: f3(), ring: f3(), little: f3() },
    });
    return { spine: { flexion: 0, lateralBend: 0, axialRotation: 15 * Math.sin(t / 3) }, neck: { flexion: 0, lateralBend: 0, axialRotation: 20 * Math.sin(t / 2.5) }, left: limb('left'), right: limb('right') };
  }
  function stepDemo() {
    const now = performance.now(); if (now - demo.lastT < 30) return; const t = (now - demo.t0) / 1000;
    const fr = demo.synthesizeFrame(demoPose(t), { width: 640, height: 480, noise: 0.003, pixelNoise: 0.8, rng: demo.rng, center: [0.5, 0.5], camDistance: 2.6 });
    const res = demo.pipeline.process({ t: now, width: 640, height: 480, landmarks: fr.landmarks, worldLandmarks: fr.worldLandmarks, hands: fr.hands });
    const dt = demo.lastT ? (now - demo.lastT) / 1000 : 0; demo.lastT = now;
    if (dt > 0) demo.fps = demo.fps ? demo.fps + (1 / dt - demo.fps) * 0.1 : 1 / dt;
    res.fps = demo.fps; res.calibrating = demo.pipeline.calibrating; res.width = 640; res.height = 480;
    drawDemo2D(fr); onResult(res);
  }
  const BONES2D = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 31], [28, 32], [27, 29], [28, 30], [0, 2], [0, 5]];
  function drawDemo2D(fr) {
    const g = demoCanvas.getContext('2d'); const W = 640, H = 480; g.fillStyle = '#5d6f79'; g.fillRect(0, 0, W, H);
    const P = fr.landmarks.map((l) => [l.x * W, l.y * H]); g.strokeStyle = g.fillStyle = '#c3d0d6'; g.lineWidth = 3;
    for (const [a, b] of BONES2D) { g.beginPath(); g.moveTo(...P[a]); g.lineTo(...P[b]); g.stroke(); }
    for (const p of P) { g.beginPath(); g.arc(p[0], p[1], 3.5, 0, 7); g.fill(); }
  }

  // ---------- results ----------
  function say(text) { // shown at once, but not swapped more often than every 1.2 s
    const now = performance.now(); if (text === said || (text && now - sayT < 1200)) return; said = text; sayT = now; $('coach').textContent = text; $('coach').hidden = !text;
  }
  const probe = document.createElement('canvas'); probe.width = probe.height = 12; const pg = probe.getContext('2d', { willReadFrequently: true });
  function measureLight() { pg.drawImage(frameCanvas, 0, 0, 12, 12); const d = pg.getImageData(0, 0, 12, 12).data; let s = 0; for (let i = 0; i < d.length; i += 4) s += 0.3 * d[i] + 0.59 * d[i + 1] + 0.11 * d[i + 2]; luma = s / 144; }

  function onResult(res) {
    if (!running()) return;
    const now = performance.now(); last = res; dirty = true;
    if (!demo && frameCanvas.style.display !== 'block') frameCanvas.style.display = 'block'; // first analysed frame is in
    if (shadeCanvas.style.display !== 'block') shadeCanvas.style.display = 'block';
    if (!demo && ++frames % 30 === 1) measureLight();
    const v = overlay.solve(res);
    if (v.mode === 'none') { if (now - lastGood > HOLD_MS) { view = v; drawShade(shadeCanvas._g ||= shadeCanvas.getContext('2d'), null, 1, 1); } }
    else {
      view = v; lastGood = lostSince = now;
      rig.setHiddenSegments(v.hidden); rig.setJaw(res.jaw ? res.jaw.open : 0);
      rig.setConfidence($('camFade').checked ? v.confidence : null, 0.35, v.exempt);
      const k = 320 / Math.max(res.width, res.height), w = Math.round(res.width * k), h = Math.round(res.height * k);
      if (shadeCanvas.width !== w || shadeCanvas.height !== h) { shadeCanvas.width = w; shadeCanvas.height = h; }
      drawShade(shadeCanvas._g ||= shadeCanvas.getContext('2d'), res, res.width, res.height);
    }
    updateField(res);
    say(coach(res, { part: prefs.part, luma, lostMs: now - lostSince }));
    if (frames % 15 === 0) { const t = statusLines(res); $('camFps').textContent = t[0]; $('camPart').textContent = t[1]; }
  }

  /** how the app is doing on this device (settings; copied for a report) */
  function statusLines(res) {
    const i = res?.info ?? {}, ms = (v) => (v ? `${Math.round(v)} ミリ秒` : '—');
    return [`いまの速さ：毎秒 ${(res?.fps ?? 0).toFixed(0)} コマ（${{ lite: '軽量', full: '標準', heavy: '高精度' }[i.poseVariant] ?? ''}モデル、${i.poseDelegate === 'GPU' ? 'GPU' : 'CPU'}）`,
      `腕・脚の認識：${{ ready: `動作中（1回 ${ms(res?.partMs)}）`, loading: '準備中', failed: `起動できません（${i.partError}）`, off: 'オフ' }[i.partModel] ?? '—'}`,
      `1コマの処理：${ms(res?.inferenceMs)}、判定：${res?.scene ?? '—'}、選択：${prefs.part}`, `映像：${res?.width ?? 0}×${res?.height ?? 0}、体・手・顔：${[i.poseDelegate, i.handDelegate, i.faceDelegate].map((d) => d ?? '—').join('/')}`, `版：${BUILD}`, navigator.userAgent];
  }
  $('camReport').addEventListener('click', async () => {
    const t = statusLines(last).join('\n'); let ok = false; try { await navigator.clipboard.writeText(t); ok = true; } catch { /* shown instead */ }
    $('camReportText').hidden = false; $('camReportText').textContent = (ok ? 'コピーしました。\n' : '長押しでコピーしてください。\n') + t;
  });

  // ---------- light field ----------
  /** lowest line for the frame: above the controls when they lie along the bottom edge */
  function fieldFloor() { const vh = viewport.clientHeight, c = $('controls'); return c.offsetWidth >= viewport.clientWidth * 0.6 ? c.offsetTop + 18 : vh - 10; }
  function updateField(res) {
    const r = rects.video; if (!r) return; const f = view.mode === 'none' ? null : fieldOf(res, res.width, res.height); const k = r.w / r.W;
    let t;
    if (f) { const [a, b] = mirror ? [res.width - f.x1, res.width - f.x0] : [f.x0, f.x1]; t = [r.x + a * k, r.y + f.y0 * k, r.x + b * k, r.y + f.y1 * k]; }
    else t = [r.x + r.w * 0.2, r.y + r.h * 0.14, r.x + r.w * 0.8, r.y + r.h * 0.7];
    // keep the frame on the visible part of the screen, clear of the buttons
    const vw = viewport.clientWidth, vh = viewport.clientHeight; const under = t[0] < 150 || t[2] > vw - 100; t = [Math.max(8, t[0]), Math.max(under ? 84 : 34, t[1]), Math.min(r.area.x + r.area.w - 8, t[2]), Math.min(fieldFloor(), t[3])];
    const now = performance.now(), a = 1 - Math.exp(-(now - boxT) / 110); boxT = now; box = box ? box.map((v, i) => v + (t[i] - v) * a) : t;
    field.hidden = false; field.classList.toggle('searching', !f); field.classList.toggle('small', box[2] - box[0] < 130); field.classList.toggle('swap', !!f && !!res.limbs);
    field.style.transform = `translate(${box[0].toFixed(1)}px, ${box[1].toFixed(1)}px)`; field.style.width = `${Math.max(40, box[2] - box[0]).toFixed(1)}px`; field.style.height = `${Math.max(40, box[3] - box[1]).toFixed(1)}px`;
    const [l, rr] = f ? (mirror ? [f.right, f.left] : [f.left, f.right]) : ['', '']; if ($('markL').textContent !== l) $('markL').textContent = l; if ($('markR').textContent !== rr) $('markR').textContent = rr;
    const d = view.mode === 'none' ? '' : describe(res); if ($('camStatus').textContent !== d) $('camStatus').textContent = d;
  }

  // ---------- layout & rendering ----------
  /** picture rectangle: fills the screen when the aspect ratios are close (≤ 18 % enlarged), else fits inside */
  function layout() {
    const Cw = viewport.clientWidth, Ch = viewport.clientHeight; let area = { x: 0, y: 0, w: Cw, h: Ch }, a3 = null;
    // the controls lie in a column on the right (landscape) or along the bottom edge (portrait)
    const c0 = $('controls'), column = c0.offsetWidth < Cw * 0.6; if (column) area.w = Cw - c0.offsetWidth; const free = column ? Ch : c0.offsetTop + 28;
    if (side3D) {
      if (Cw >= Ch) { const w = area.w / 2; area = { x: 0, y: 0, w, h: Ch }; a3 = { x: w, y: 0, w, h: Ch }; } else { const h = free / 2; area = { x: 0, y: 0, w: Cw, h }; a3 = { x: 0, y: h, w: Cw, h }; }
    }
    const W = demo ? 640 : (video.videoWidth || 640), H = demo ? 480 : (video.videoHeight || 480); const key = [Cw, Ch, W, H, side3D, document.body.dataset.state].join();
    if (key === rects.key) return; rects.key = key; dirty = true;
    const inside = Math.min(area.w / W, area.h / H), cover = Math.max(area.w / W, area.h / H); const k = side3D ? inside : Math.min(cover, inside * 1.18);
    const y = !column && !side3D ? Math.max(0, (free - H * k) / 2) : area.y + (area.h - H * k) / 2; // portrait: between the top and the controls
    const vr = { x: area.x + (area.w - W * k) / 2, y, w: W * k, h: H * k, W, H, area };
    for (const c of [video, demoCanvas, frameCanvas, shadeCanvas]) Object.assign(c.style, { left: `${vr.x}px`, top: `${vr.y}px`, width: `${vr.w}px`, height: `${vr.h}px` });
    rects.video = vr; rects.view3D = a3; box = null;
  }
  const flip = new THREE.Matrix4().makeScale(-1, 1, 1);
  function overlayRoot(mirrored = mirror) { // pin-hole camera at the origin, skeleton at view.T
    const root = rig.root, vr = rects.video; persp.fov = view.fovY; persp.aspect = vr.W / vr.H; persp.updateProjectionMatrix();
    root.matrixAutoUpdate = false; root.matrix.makeTranslation(view.T.x, view.T.y, view.T.z); if (mirrored) root.matrix.premultiply(flip);
    root.matrixWorldNeedsUpdate = true; root.updateMatrixWorld(true);
  }
  function modelRoot() { const root = rig.root; root.matrixAutoUpdate = true; root.position.copy(pelvisCenter); root.quaternion.identity(); root.scale.set(1, 1, 1); root.updateMatrixWorld(true); }
  function render(dt = 0) {
    if (!running()) { renderIntro(dt); return; }
    if (demo) stepDemo();
    layout(); if (!dirty && !side3D) return; dirty = false;
    const Cw = viewport.clientWidth, Ch = viewport.clientHeight;
    renderer.setScissorTest(false); renderer.setViewport(0, 0, Cw, Ch); renderer.clear();
    const ac = renderer.autoClear; renderer.autoClear = false; renderer.setScissorTest(true);
    if (view.mode === 'persp') {
      overlayRoot(); const r = rects.video, a = r.area;
      renderer.setViewport(r.x, Ch - r.y - r.h, r.w, r.h); renderer.setScissor(a.x, Ch - a.y - a.h, a.w, a.h);
      renderer.render(scene, persp);
    }
    if (rects.view3D && !['hand', 'face', 'arm', 'leg', 'none'].includes(view.framing)) {
      const r = rects.view3D; modelRoot(); simCamera.aspect = r.w / r.h; simCamera.updateProjectionMatrix();
      renderer.setViewport(r.x, Ch - r.y - r.h, r.w, r.h); renderer.setScissor(r.x, Ch - r.y - r.h, r.w, r.h);
      renderer.render(scene, simCamera);
    }
    renderer.setScissorTest(false); renderer.autoClear = ac;
  }

  // start screen: the skeleton in the light field, turning slightly
  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  function introPose() {
    overlay.setDims({ ...DEFAULT_DIMS }); rig.setHiddenSegments(null); rig.setConfidence(null); rig.setJaw(0);
    rig.setPose({ left: { forearm: { pronation: -40 }, shoulder: { elevation: 12 } }, right: { forearm: { pronation: -40 }, shoulder: { elevation: 12 } } }, { useRoot: false });
  }
  function renderIntro(dt) {
    const Cw = viewport.clientWidth, Ch = viewport.clientHeight; if (!Cw || !Ch) return; introT += dt; modelRoot();
    const yaw = calm.matches ? 0.35 : 0.5 * Math.sin(introT * 0.5); const h = Cw > Ch ? 1.75 : 1.95, top = 1.74 + 66 * h / Ch; const d = h / 2 / Math.tan(introCam.fov * Math.PI / 360);
    introCam.aspect = Cw / Ch; introCam.position.set(d * Math.sin(yaw), top - h / 2, d * Math.cos(yaw)); introCam.lookAt(0, top - h / 2, 0.05); introCam.updateProjectionMatrix();
    const left = Cw > Ch && Ch < 520 ? Cw * 0.25 : 0; // low landscape: skeleton left, text right
    renderer.setScissorTest(false); renderer.setViewport(-left, 0, Cw, Ch); renderer.render(scene, introCam);
    const m = Ch / h; field.hidden = document.body.dataset.state !== 'idle'; field.classList.remove('searching');
    const w = Math.min(Cw - 32, 0.72 * m), y0 = (top - 1.74) * m, y1 = Math.min(0.98 * m, Ch * (left ? 0.94 : 0.56));
    field.style.transform = `translate(${(Cw - w) / 2 - left}px, ${y0}px)`; field.style.width = `${w}px`; field.style.height = `${y1 - y0}px`;
    $('markL').textContent = 'R'; $('markR').textContent = 'L'; $('camStatus').textContent = ''; box = null;
  }

  // ---------- still picture ----------
  async function capture() {
    if (!running() || !rects.video) return; const r = rects.video, W = r.W, H = r.H;
    dirty = true; render(); // the drawing buffer is only readable in the frame it was drawn
    const c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d'); const t = prefs.mix / 100;
    const mirrored = (fn) => { g.save(); if (mirror) { g.translate(W, 0); g.scale(-1, 1); } fn(); g.restore(); };
    mirrored(() => g.drawImage(demo ? demoCanvas : frameCanvas, 0, 0, W, H));
    g.fillStyle = `rgba(0,0,0,${0.35 * t})`; g.fillRect(0, 0, W, H);
    mirrored(() => { g.globalAlpha = 0.95 * t; if ('filter' in g) g.filter = `blur(${Math.round(10 * W / r.w)}px)`; g.drawImage(shadeCanvas, 0, 0, W, H); });
    const gl = renderer.domElement, q = gl.width / viewport.clientWidth;
    const sx = Math.max(0, r.x), sy = Math.max(0, r.y), ex = Math.min(viewport.clientWidth, r.x + r.w), ey = Math.min(viewport.clientHeight, r.y + r.h), k = W / r.w;
    g.save(); g.globalAlpha = Math.min(1, 1.6 * t); if (rig.getStyle() === 'xray') g.globalCompositeOperation = 'lighter';
    g.drawImage(gl, sx * q, sy * q, (ex - sx) * q, (ey - sy) * q, (sx - r.x) * k, (sy - r.y) * k, (ex - sx) * k, (ey - sy) * k); g.restore();
    // side markers and the notice belong to the picture
    const f = last && fieldOf(last, W, H); const u = Math.max(W, H) / 1280;
    g.textBaseline = 'top'; g.shadowColor = 'rgba(0,0,0,.8)'; g.shadowBlur = 6 * u; g.fillStyle = '#eef3f5';
    if (f) { const [a, b, L, R] = mirror ? [W - f.x1, W - f.x0, f.right, f.left] : [f.x0, f.x1, f.left, f.right]; g.font = `700 ${Math.round(44 * u)}px sans-serif`; const y = Math.max(12 * u, f.y0); if (L) g.fillText(L, a + 8 * u, y); if (R) { g.textAlign = 'right'; g.fillText(R, b - 8 * u, y); g.textAlign = 'left'; } }
    g.font = `${Math.round(20 * u)}px sans-serif`; g.textBaseline = 'bottom'; g.fillText('教育用の推定モデル（実際の骨ではありません）　骨モデル：BodyParts3D © DBCLS, CC BY-SA 2.1 JP', 14 * u, H - 10 * u, W - 28 * u);
    const blob = await new Promise((res) => c.toBlob(res, 'image/png')); if (!blob) return;
    const url = URL.createObjectURL(blob); const name = `bonesim_${new Date().toISOString().slice(0, 19).replace(/[-:T]/g, '')}.png`;
    $('reviewImg').src = url; $('reviewSave').href = url; $('reviewSave').download = name;
    const file = new File([blob], name, { type: 'image/png' }); const canShare = !!navigator.canShare?.({ files: [file] });
    $('reviewShare').hidden = !canShare; $('reviewShare').onclick = () => navigator.share({ files: [file] }).catch(() => {});
    // the picture without bones: what went wrong can only be judged (and learned from) with the original
    const o = document.createElement('canvas'); o.width = W; o.height = H; o.getContext('2d').drawImage(demo ? demoCanvas : frameCanvas, 0, 0, W, H); const plain = await new Promise((res) => o.toBlob(res, 'image/jpeg', 0.93));
    $('reviewPlain').hidden = !plain; if (plain) { const f2 = new File([plain], name.replace('.png', '_original.jpg'), { type: 'image/jpeg' }); $('reviewPlain').onclick = () => {
      if (navigator.canShare?.({ files: [f2] })) { navigator.share({ files: [f2] }).catch(() => {}); return; }
      const a = document.createElement('a'); a.href = URL.createObjectURL(plain); a.download = f2.name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }; }
    $('review').showModal();
  }

  return {
    enter() {
      active = true; ui.setTeach(null); rig.setUseRoot(true); introPose(); setState('idle'); rects.key = '';
      if (resume) { resume = false; start(); return; }
      // camera already allowed for this page → open straight into the picture
      navigator.permissions?.query({ name: 'camera' }).then((p) => { if (p.state === 'granted' && active && !running() && !starting && !navigator.webdriver) start(); }).catch(() => {});
    },
    exit() {
      resume = !!stream; active = false; stop(); field.hidden = true; shadeCanvas.style.display = 'none'; rig.setConfidence(null); rig.setJaw(0); rig.setHiddenSegments(null);
      renderer.domElement.style.opacity = 1; rig.root.matrixAutoUpdate = true; rig.setUseRoot(false);
      simCamera.aspect = viewport.clientWidth / viewport.clientHeight; simCamera.updateProjectionMatrix();
    },
    render, invalidate() { dirty = true; },
    /** last tracking result (tests, debugging) */
    get last() { return last; },
    /** camera + screen rectangle for tapping a bone (on the picture, or in the 3D view beside it) */
    pickCamera(e) {
      const vb = viewport.getBoundingClientRect(), x = e.clientX - vb.left, y = e.clientY - vb.top; const on = (r) => r && x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h;
      const at = (r, camera) => ({ camera, rect: { left: vb.left + r.x, top: vb.top + r.y, width: r.w, height: r.h } });
      if (on(rects.view3D)) { modelRoot(); return at(rects.view3D, simCamera); }
      if (running() && view.mode === 'persp' && on(rects.video)) { overlayRoot(); return at(rects.video, persp); }
      return null;
    },
    get active() { return active; }, get last() { return last; }, get view() { return view; },
    startDemo, start, stop, setPart, capture,
  };
}
