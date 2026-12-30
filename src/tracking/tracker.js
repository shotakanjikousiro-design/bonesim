// =====================================================================
//  tracker.js — webcam -> MediaPipe PoseLandmarker (+ HandLandmarker, FaceLandmarker) ->
//  pipeline.js -> onResult({pose, confidence, landmarks2D, worldLandmarks,
//  hands, alignment, fps, ...}).
//
//  Model loading (local-first): vendor/mediapipe/models/*.task (vendored,
//  Apache-2.0, see vendor/mediapipe/README.md) -> official Google URL
//  (storage.googleapis.com). WASM: vendor/mediapipe/wasm -> jsDelivr.
//
//  Usage:
//    const tracker = await createTracker({ video, onResult, options: { hands: true } });
//    tracker.start();  ...  await tracker.calibrate();  ...  tracker.dispose();
// =====================================================================
import './noTelemetry.js'; // must come first: blocks MediaPipe's usage-statistics upload
import { FilesetResolver, PoseLandmarker, HandLandmarker, FaceLandmarker } from '../../vendor/mediapipe/vision_bundle.mjs';
import { createPipeline } from './pipeline.js';
import { handRois, layoutHandTiles, unmapLandmarks, faceRoi, dedupeHands, shiftLandmarks } from './roi.js';
import { loadBinary, isOwnFile } from '../shared/binAsset.js';

const VENDOR = new URL('../../vendor/mediapipe/', import.meta.url);
const GCS = 'https://storage.googleapis.com/mediapipe-models';
export const MODEL_SOURCES = {
  pose_lite: [new URL('models/pose_landmarker_lite.task', VENDOR).href, `${GCS}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task`],
  pose_full: [new URL('models/pose_landmarker_full.task', VENDOR).href, `${GCS}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task`],
  pose_heavy: [new URL('models/pose_landmarker_heavy.task', VENDOR).href, `${GCS}/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task`],
  hand: [new URL('models/hand_landmarker.task', VENDOR).href, `${GCS}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`],
  face: [new URL('models/face_landmarker.task', VENDOR).href, `${GCS}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task`],
};
export const WASM_SOURCES = [new URL('wasm', VENDOR).href.replace(/\/$/, ''), 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.2/wasm'];

export const DEFAULT_TRACKER_OPTIONS = {
  modelVariant: 'auto',          // 'auto' (full, or lite where full is too slow) | 'lite' | 'full' | 'heavy'
  part: 'auto',                  // 'auto' | 'body' | 'hand' | 'face': what the user points the camera at → which models run
  hands: true,                   // run HandLandmarker (better pronation / wrist / fingers)
  face: true,                    // run FaceLandmarker (head fitted to the face, mouth opening)
  adaptive: true,                // when inference is slower than the camera, run hands / face on alternate frames
  frameCanvas: null,             // <canvas>: every analysed frame is copied here, so picture and bones stay in sync
  delegate: 'GPU',               // 'GPU' with automatic CPU fallback, or 'CPU'
  autoDelegate: true,            // if GPU inference is pathologically slow (software GL), switch to CPU
  minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
  minHandDetectionConfidence: 0.35, minHandPresenceConfidence: 0.5, // the crops are known to contain a hand
  onStatus: null,                // (msg:string) => void
  // ...plus any pipeline option (inputMirrored, landmarkFilter, stabilizer, angles, fovY, ...)
};

const bufferCache = new Map();
async function fetchFirst(urls, status) {
  let lastErr;
  for (const url of urls) {
    if (bufferCache.has(url)) return { url, buffer: bufferCache.get(url) };
    try {
      let buffer;
      if (isOwnFile(url)) buffer = await loadBinary(url); // fetch, or base64 module on the hosted page
      else {
        const r = await fetch(url);
        if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
        buffer = new Uint8Array(await r.arrayBuffer());
      }
      if (buffer.byteLength < 1000) throw new Error('file too small');
      bufferCache.set(url, buffer);
      return { url, buffer };
    } catch (e) { lastErr = e; status?.(`model not available at ${url} (${e.message}), trying next source`); }
  }
  throw new Error(`could not load model from any source: ${urls.join(', ')} — ${lastErr?.message}`);
}

let filesetPromise = null;
async function getFileset(status) {
  if (!filesetPromise) filesetPromise = (async () => {
    for (const base of WASM_SOURCES) {
      try {
        const r = await fetch(`${base}/vision_wasm_internal.js`, { method: 'HEAD' });
        if (!r.ok) throw new Error(r.status);
        const w = await fetch(`${base}/vision_wasm_internal.wasm`, { method: 'HEAD' }).catch(() => null);
        if (w?.ok) return await FilesetResolver.forVisionTasks(base);
        if (!isOwnFile(base)) throw new Error('wasm missing');
        // hosted page build: the .wasm is shipped as a base64 module -> blob: URL
        const bytes = await loadBinary(`${base}/vision_wasm_internal.wasm`);
        const wasmBinaryPath = URL.createObjectURL(new Blob([bytes], { type: 'application/wasm' }));
        return { wasmLoaderPath: `${base}/vision_wasm_internal.js`, wasmBinaryPath };
      } catch (e) { status?.(`wasm not available at ${base}`); }
    }
    throw new Error('MediaPipe wasm not found');
  })();
  return filesetPromise;
}

async function createWithFallback(Task, fileset, buffer, delegate, extra, status) {
  const tries = delegate === 'GPU' ? ['GPU', 'CPU'] : ['CPU'];
  let err;
  for (const d of tries) {
    try {
      const task = await Task.createFromOptions(fileset, { baseOptions: { modelAssetBuffer: buffer, delegate: d }, runningMode: 'VIDEO', ...extra });
      return { task, delegate: d };
    } catch (e) { err = e; status?.(`${d} delegate failed (${e.message ?? e}), falling back`); }
  }
  throw err;
}

/**
 * @param {{video: HTMLVideoElement, onResult: (r)=>void, options?: object}} args
 */
export async function createTracker({ video, onResult, options = {} }) {
  let o = { ...DEFAULT_TRACKER_OPTIONS, ...options };
  const status = (m) => { o.onStatus?.(m); };
  const pipeline = createPipeline(options);
  const fileset = await getFileset(status);
  const info = { poseModel: null, handModel: null, faceModel: null, poseDelegate: null, handDelegate: null, faceDelegate: null };

  let pose = null, hand = null, face = null;
  const costs = { pose: [], total: [] }; // recent milliseconds
  const push = (a, v, n = 40) => { a.push(v); if (a.length > n) a.shift(); };
  const med = (a) => [...a].sort((x, y) => x - y)[a.length >> 1] ?? 0;
  let variant = null; // the pose model in use ('auto' resolved)
  const LITE_KEY = 'bonesim.poseLite';
  const remembered = () => { try { return localStorage.getItem(LITE_KEY) === '1'; } catch { return false; } };
  async function loadPose() {
    variant = o.modelVariant === 'auto' ? (variant === 'lite' || remembered() ? 'lite' : 'full') : o.modelVariant;
    const key = `pose_${variant}`; costs.pose.length = 0;
    status(`loading ${key} …`);
    const { url, buffer } = await fetchFirst(MODEL_SOURCES[key], status);
    const { task, delegate } = await createWithFallback(PoseLandmarker, fileset, buffer, o.delegate, {
      numPoses: 1, outputSegmentationMasks: false,
      minPoseDetectionConfidence: o.minPoseDetectionConfidence, minPosePresenceConfidence: o.minPosePresenceConfidence,
      minTrackingConfidence: o.minTrackingConfidence,
    }, status);
    pose?.close(); pose = task;
    Object.assign(info, { poseModel: url, poseDelegate: delegate, poseVariant: variant });
    status(`pose model ${key}: ${url.startsWith(VENDOR.href) ? 'local' : 'remote'} (${delegate})`);
  }
  async function loadHand() {
    const { url, buffer } = await fetchFirst(MODEL_SOURCES.hand, status);
    const { task, delegate } = await createWithFallback(HandLandmarker, fileset, buffer, o.delegate, {
      numHands: 2, minHandDetectionConfidence: o.minHandDetectionConfidence,
      minHandPresenceConfidence: o.minHandPresenceConfidence, minTrackingConfidence: o.minTrackingConfidence,
    }, status);
    hand?.close(); hand = task;
    Object.assign(info, { handModel: url, handDelegate: delegate });
  }
  async function loadFace() {
    const { url, buffer } = await fetchFirst(MODEL_SOURCES.face, status);
    const { task, delegate } = await createWithFallback(FaceLandmarker, fileset, buffer, o.delegate, {
      numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
      minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    }, status);
    face?.close(); face = task;
    Object.assign(info, { faceModel: url, faceDelegate: delegate });
  }
  await loadPose();
  if (o.face) { try { await loadFace(); } catch (e) { status(`face tracking disabled: ${e.message}`); o.face = false; } }
  if (o.hands) { try { await loadHand(); } catch (e) { status(`hands disabled: ${e.message}`); o.hands = false; } }

  // GPU sanity check: some machines expose only a software WebGL; CPU (XNNPACK) is then much faster.
  // After that, 'auto' falls back to the light pose model where the standard one is too slow.
  let warm = 0, cpuChecked = !o.autoDelegate, switching = false;
  function watchSpeed(ms) {
    if (switching || ++warm < 5) return; // the first runs compile shaders
    push(costs.pose, ms); if (costs.pose.length < 20) return; const m = med(costs.pose);
    if (!cpuChecked && info.poseDelegate === 'GPU') {
      cpuChecked = true;
      if (m > 120) {
        status(`GPU inference slow (${m.toFixed(0)} ms/frame) — switching to CPU`);
        o.delegate = 'CPU'; switching = true;
        loadPose().then(() => (o.hands ? loadHand() : null)).then(() => (o.face ? loadFace() : null))
          .catch((e) => status(`CPU fallback failed: ${e.message}`)).finally(() => { switching = false; warm = 0; });
        return;
      }
    }
    if (o.modelVariant === 'auto' && variant === 'full' && (m > 40 || med(costs.total) > 75)) {
      variant = 'lite'; switching = true; try { localStorage.setItem(LITE_KEY, '1'); } catch { /* private mode */ }
      loadPose().catch((e) => status(`light model unavailable: ${e.message}`)).finally(() => { switching = false; warm = 0; });
    }
  }
  let running = false, rafId = 0, vfcId = 0, lastTs = 0, lastVideoTime = -1, frameNo = 0;
  let fps = 0, lastFrameT = 0, busy = false;
  let costMs = 0, stagger = false; // adaptive scheduling of the hand / face models
  const fctx = () => (o.frameCanvas ? (o.frameCanvas._ctx ||= o.frameCanvas.getContext('2d', { alpha: false })) : null);

  // ---------- magnified crops (roi.js) ----------
  const TILE = 256;
  const makeCanvas = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; c._ctx = c.getContext('2d', { alpha: false }); return c; };
  let handCanvas = null, faceCanvas = null;
  function crop(c, src, tiles) { const g = c._ctx; g.fillStyle = '#000'; g.fillRect(0, 0, c.width, c.height); for (const t of tiles) g.drawImage(src, t.sx, t.sy, t.sw, t.sh, t.dx, t.dy, t.dw, t.dh); }
  /** where to look for hands: crops at the wrists of a body in view, else the whole frame; switch over after misses */
  let handSearch = 'crop', handMisses = 0;
  const parseHands = (hr) => (hr.landmarks || []).map((lm, i) => ({ landmarks: lm, worldLandmarks: hr.worldLandmarks?.[i], handedness: hr.handedness?.[i] ?? hr.handednesses?.[i] }));
  function detectHands(src, ts, lm, W, H) {
    const rois = handRois(lm, W, H); const useCrop = rois.length > 0 && rois[0].size < 0.6 * Math.min(W, H) && handSearch === 'crop';
    let hands;
    if (useCrop) {
      handCanvas ||= makeCanvas(2 * TILE, TILE); const { tiles } = layoutHandTiles(rois, TILE); crop(handCanvas, src, tiles);
      hands = parseHands(hand.detectForVideo(handCanvas, ts))
        .map((h) => ({ ...h, landmarks: unmapLandmarks(h.landmarks, tiles, handCanvas.width, handCanvas.height, W, H) })).filter((h) => h.landmarks);
      hands = dedupeHands(hands, W, H);
    } else hands = parseHands(hand.detectForVideo(src, ts));
    if (hands.length || !rois.length) handMisses = 0;
    else if (++handMisses >= 10) { handMisses = 0; handSearch = handSearch === 'crop' ? 'full' : 'crop'; }
    if (!hands.length && !rois.length) handSearch = 'crop';
    return hands;
  }
  function detectFace(src, ts, lm, W, H) {
    const r = faceRoi(lm, W, H); if (!r) return faceOf(face.detectForVideo(src, ts));
    faceCanvas ||= makeCanvas(TILE, TILE); const t = [{ ...r, dx: 0, dy: 0, dw: TILE, dh: TILE }]; crop(faceCanvas, src, t);
    const f = faceOf(face.detectForVideo(faceCanvas, ts)); if (!f) return null;
    return { ...f, landmarks: unmapLandmarks(f.landmarks, t, TILE, TILE, W, H) };
  }
  /** FaceLandmarker result → {landmarks, matrix, jawOpen} */
  function faceOf(fr) {
    const lm = fr?.faceLandmarks?.[0]; if (!lm) return null;
    const cats = fr.faceBlendshapes?.[0]?.categories; let jawOpen;
    if (cats) for (const c of cats) if (c.categoryName === 'jawOpen') { jawOpen = c.score; break; }
    return { landmarks: lm, matrix: fr.facialTransformationMatrixes?.[0]?.data ?? null, jawOpen };
  }

  // ---------- results of an earlier frame, carried along with the body ----------
  // Hands and face are not analysed on every frame. Reusing old landmarks as they are would leave
  // the hand behind the arm, so they are moved by what the wrist / face has moved since.
  const KEEP_MS = 220; let hands0 = [], face0 = null;
  const FACE_PTS = [0, 2, 5, 7, 8];
  const faceRef = (lm) => (lm ? FACE_PTS.reduce((a, i) => [a[0] + lm[i].x / 5, a[1] + lm[i].y / 5], [0, 0]) : null);
  function tagHand(h, lm, ts) { // which body wrist the hand hangs on
    let ref = null, best = Infinity; const L = h.landmarks; const len = Math.max(1e-6, Math.hypot(L[0].x - L[9].x, L[0].y - L[9].y));
    if (lm) for (const i of [15, 16]) { const d = Math.hypot(L[0].x - lm[i].x, L[0].y - lm[i].y); if (d < best && d < 1.5 * len) { best = d; ref = i; } }
    return { h, ts, ref, at: ref === null ? null : [lm[ref].x, lm[ref].y] };
  }
  const carry = (r, lm) => { if (r.ref === null || !lm) return r.h; const dx = lm[r.ref].x - r.at[0], dy = lm[r.ref].y - r.at[1]; return { ...r.h, landmarks: shiftLandmarks(r.h.landmarks, dx, dy) }; };
  const hasVFC = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;
  const schedule = () => {
    if (!running) return;
    if (hasVFC) vfcId = video.requestVideoFrameCallback(step); else rafId = requestAnimationFrame(step);
  };
  function step() {
    schedule();
    if (busy || !pose || video.readyState < 2 || !video.videoWidth) return;
    if (!hasVFC && video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;
    busy = true;
    try {
      let ts = performance.now(); if (ts <= lastTs) ts = lastTs + 1; lastTs = ts;
      // Freeze the frame: all models analyse the same picture, and that picture is what is shown
      // under the bones (a live <video> would already be a few frames ahead of the overlay).
      const W = video.videoWidth, H = video.videoHeight; let src = video;
      const g = fctx();
      if (g) {
        const c = o.frameCanvas; if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
        g.drawImage(video, 0, 0, W, H); src = c;
      }
      const t0 = performance.now();
      // the chosen part decides which models run: fewer models → more frames per second
      const wantPose = o.part !== 'hand' && o.part !== 'face', wantHand = o.hands && hand && o.part !== 'face', wantFace = o.face && face && o.part !== 'hand';
      let lm = null, wl = null;
      if (wantPose) {
        const pr = pose.detectForVideo(src, ts); lm = pr.landmarks?.[0] ?? null; wl = pr.worldLandmarks?.[0] ?? null;
        watchSpeed(performance.now() - t0);
      }
      const split = stagger && wantHand && wantFace; // alternate hands / face
      const runHand = wantHand && !(split && frameNo % 2 === 1), runFace = wantFace && !(split && frameNo % 2 === 0);
      if (runHand) {
        const found = detectHands(src, ts, lm, W, H).map((h) => tagHand(h, lm, ts));
        // a hand missed for a moment stays where its wrist goes instead of blinking
        for (const r of hands0) if (found.length < 2 && r.ref !== null && ts - r.ts < KEEP_MS && !found.some((q) => q.ref === r.ref) && lm) found.push(r);
        hands0 = found;
      } else if (!wantHand) hands0 = [];
      if (runFace) { const f = detectFace(src, ts, lm, W, H); if (f) face0 = { f, ts, at: faceRef(lm) }; else if (face0 && ts - face0.ts > KEEP_MS) face0 = null; } else if (!wantFace) face0 = null;
      const handsRes = wantHand ? hands0.map((r) => (r.ts === ts ? r.h : carry(r, lm))) : null;
      let faceRes = face0?.f ?? null;
      if (face0 && face0.ts !== ts && face0.at && lm) { const c = faceRef(lm); faceRes = { ...face0.f, landmarks: shiftLandmarks(face0.f.landmarks, c[0] - face0.at[0], c[1] - face0.at[1]) }; }
      frameNo++;
      const spent = performance.now() - t0; push(costs.total, spent);
      if (o.adaptive) { // slower than ≈ 24 fps → alternate hands / face; fast again → both every frame
        const ms = spent * (split ? 1.35 : 1); costMs = costMs ? costMs + (ms - costMs) * 0.1 : ms;
        if (frameNo > 15) stagger = costMs > 200 ? false : costMs > 42 ? true : costMs < 28 ? false : stagger; // very slow: results of an earlier frame would be too old
      } else stagger = false;
      // world landmarks carry no reliable visibility in some builds: copy from image landmarks
      const world = wl && lm ? wl.map((w, i) => ({ x: w.x, y: w.y, z: w.z, visibility: lm[i]?.visibility ?? w.visibility, presence: lm[i]?.presence ?? w.presence })) : null;
      const res = pipeline.process({ t: ts, width: W, height: H, landmarks: lm, worldLandmarks: world, hands: handsRes, face: faceRes });
      const dt = lastFrameT ? (ts - lastFrameT) / 1000 : 0; lastFrameT = ts;
      if (dt > 0) fps = fps ? fps + (1 / dt - fps) * 0.1 : 1 / dt;
      res.fps = fps; res.info = info; res.calibrating = pipeline.calibrating; res.inferenceMs = costMs; res.staggered = stagger; res.width = W; res.height = H;
      onResult?.(res);
    } catch (e) {
      status(`tracking error: ${e.message ?? e}`);
    } finally { busy = false; }
  }

  const stop = () => { running = false; if (hasVFC && vfcId) video.cancelVideoFrameCallback?.(vfcId); cancelAnimationFrame(rafId); };
  return {
    start() { if (running) return; running = true; schedule(); },
    stop,
    /** stand still facing the camera, arms slightly away from the body */
    calibrate(opts) { return pipeline.calibrate(opts); },
    setCalibration: (c) => pipeline.setCalibration(c),
    getCalibration: () => pipeline.getCalibration(),
    async setOptions(opts = {}) {
      const prev = o; o = { ...o, ...opts };
      pipeline.setOptions(opts);
      if (opts.part && opts.part !== prev.part) { hands0 = []; face0 = null; handSearch = 'crop'; stagger = false; costMs = 0; }
      if (opts.modelVariant === 'auto') { variant = null; try { localStorage.removeItem(LITE_KEY); } catch { /* private mode */ } }
      if (opts.modelVariant && opts.modelVariant !== prev.modelVariant || opts.delegate && opts.delegate !== prev.delegate) await loadPose();
      if (o.hands && !hand) { try { await loadHand(); } catch (e) { status(`hands unavailable: ${e.message}`); o.hands = false; } }
      if (!o.hands) hands0 = [];
      if (o.face && !face) { try { await loadFace(); } catch (e) { status(`face tracking unavailable: ${e.message}`); o.face = false; } }
      if (!o.face) face0 = null;
      if (opts.face !== undefined) pipeline.setOptions({ useFace: !!o.face });
    },
    get options() { return { ...o, ...pipeline.options }; },
    get info() { return info; },
    pipeline,
    dispose() { stop(); pose?.close(); hand?.close(); face?.close(); pose = hand = face = null; },
  };
}
