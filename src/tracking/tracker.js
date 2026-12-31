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
import { createLimbNet, limbRegion } from './limbNet.js';
import { createLimbTracker, limbScale, sideFromBody } from './limbTrack.js';
import { createSceneDecider, verifyBody, verifyHand, bodyRegion, personEvidence } from './scene.js';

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
  part: 'auto',                  // 'auto' | 'body' | 'arm' | 'leg' | 'hand' | 'face': what the user points the camera at → which models run
  limbs: true,                   // part model: arms / legs on their own, and a check of what the other models claim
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
  const netLoading = o.limbs ? createLimbNet({ onStatus: status }) : null; netLoading?.catch(() => { /* reported where it is awaited */ });
  const fileset = await getFileset(status);
  const info = { poseModel: null, handModel: null, faceModel: null, poseDelegate: null, handDelegate: null, faceDelegate: null, partModel: o.limbs ? 'loading' : 'off', partError: '' };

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

  // part model (limbNet.js): decides in 'auto' what is in the picture; tracks single arms and legs
  // (loaded alongside the others; on a slow line tracking starts without it after a while)
  let net = null;
  if (netLoading) { status('loading part model …'); await Promise.race([netLoading.then((n) => { net = n; info.partModel = 'ready'; }).catch((e) => { info.partModel = 'failed'; info.partError = String(e.message ?? e); status(`part model unavailable: ${info.partError}`); }), new Promise((r) => { setTimeout(r, 15000); })]); }
  const decider = createSceneDecider(), limbT = createLimbTracker(); let parts = null, netAt = -1e9, epoch = 0;
  const FRESH_MS = 900;
  /** scene to work on now; without the part model 'auto', 'arm' and 'leg' behave as 'body' (hands and face included) */
  const sceneNow = () => (net?.ok ? (o.part !== 'auto' ? o.part : decider.current) : ['hand', 'face'].includes(o.part) ? o.part : 'body');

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
  function cropHands(src, ts, rois, W, H) {
    handCanvas ||= makeCanvas(2 * TILE, TILE); const { tiles } = layoutHandTiles(rois, TILE); crop(handCanvas, src, tiles);
    return dedupeHands(parseHands(hand.detectForVideo(handCanvas, ts))
      .map((h) => ({ ...h, landmarks: unmapLandmarks(h.landmarks, tiles, handCanvas.width, handCanvas.height, W, H) })).filter((h) => h.landmarks), W, H);
  }
  function detectHands(src, ts, lm, W, H) {
    const rois = handRois(lm, W, H); const useCrop = rois.length > 0 && rois[0].size < 0.6 * Math.min(W, H) && handSearch === 'crop';
    const hands = useCrop ? cropHands(src, ts, rois, W, H) : parseHands(hand.detectForVideo(src, ts));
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
  const count = (ts) => { const dt = lastFrameT ? (ts - lastFrameT) / 1000 : 0; lastFrameT = ts; if (dt > 0) fps = fps ? fps + (1 / dt - fps) * 0.1 : 1 / dt; };
  const common = (res, W, H) => Object.assign(res, { fps, info, calibrating: pipeline.calibrating, inferenceMs: costMs, staggered: stagger, width: W, height: H, scene: sceneNow(), partMs: net?.ms ?? null, parts });

  /** strictly rising clock: MediaPipe stops for good when a model is given the same time twice */
  const tick = () => { let t = performance.now(); if (t <= lastTs) t = lastTs + 1; lastTs = t; return t; };
  let failed = 0, reloads = 0;
  /** a model graph that has failed once keeps failing: load the models again */
  function onError(e) {
    status(`tracking error: ${e.message ?? e}`); if (++failed < 3 || switching || reloads >= 2) return; failed = 0; reloads++; switching = true;
    loadPose().then(() => (o.hands ? loadHand() : null)).then(() => (o.face ? loadFace() : null)).catch((q) => status(`reload failed: ${q.message}`)).finally(() => { switching = false; });
  }

  // ---------- an arm or a leg on its own ----------
  const SEARCH = [{}, { who: 'person' }, { far: true }, { mirror: true }, { who: 'person', mirror: true }, { mirror: true, far: true }];
  let back = null, limbNo = 0, looks = 0, far = false, people = null, bodyLooks = 0, pairAt = -1e9, bodyYes = 0, bodySeen = null, sideAt = -1e9, askAt = -1e9, handAt = -1e9;
  /** is there a hand where the hand model says so? what both part models see there counts, a foot too */
  function handSeen(h, r, min, aspect) {
    const L = [r, people && performance.now() - people.at < 1500 && people !== r ? people : null].filter(Boolean); const peaks = {}; for (const q of L) for (const [k, v] of Object.entries(q.peaks)) (peaks[k] ||= []).push(...v);
    return verifyHand(h.landmarks, { peaks }, aspect, min);
  }
  /** the hand model on a close-up of each arm's hand */
  let handTrouble = 0, poseTrouble = 0;
  /** the body model on one picture; its trouble must not stop the limb either */
  function askPose(src) { if (!pose || poseTrouble > 2) return null; try { const lm = pose.detectForVideo(src, tick()).landmarks?.[0] ?? null; poseTrouble = 0; return lm; } catch (e) { poseTrouble++; status(`tracking error (body): ${e.message ?? e}`); return null; } }
  function armHands(src, t, arms, W, H) {
    const rois = arms.slice(0, 2).filter((T) => T.px.wrist && !T.px.wrist.inferred).map((T, i) => {
      const w = T.px.wrist, h = T.px.hand, e = T.px.elbow; const d = h ? [h.x - w.x, h.y - w.y] : e ? [(w.x - e.x) * 0.33, (w.y - e.y) * 0.33] : [0, 0];
      return { side: i ? 'right' : 'left', cx: w.x + d[0], cy: w.y + d[1], size: Math.max(0.42 * T.scale, 0.08 * Math.max(W, H)) };
    });
    if (!rois.length || handTrouble > 2) return [];
    try { const r = cropHands(src, t, rois, W, H); handTrouble = 0; return r; } catch (e) { // the arm is shown without fingers rather than not at all
      status(`tracking error (hand): ${e.message ?? e}`); if (++handTrouble === 3) loadHand().then(() => { handTrouble = 0; }).catch(() => { /* stays off */ }); return [];
    }
  }
  async function limbStep(scene) {
    const mine = epoch, W = video.videoWidth, H = video.videoHeight; const ts = tick();
    back ||= makeCanvas(W, H); if (back.width !== W || back.height !== H) { back.width = W; back.height = H; }
    back._ctx.drawImage(video, 0, 0, W, H); // analysed and shown: the same picture (as in the body path)
    // close-up pass on the tracked limb; every few frames, and while searching, the whole picture
    const own = limbT.tracks.filter((T) => T.type === scene);
    const region = own.length === 1 && limbNo++ % 5 !== 0 ? limbRegion(own[0], W, H) : null;
    // while searching: both models in turn, the picture as it is, mirrored and from farther away;
    // once a limb is followed, only the limb model, from the distance the limb was found from
    const look = own.length ? { far } : SEARCH[looks++ % SEARCH.length];
    const r = await net.detect(back, W, H, region, look);
    if (mine !== epoch || !running) return; if (!r) return;
    if (r.full) { netAt = ts; if (r.who === 'person') parts = people = r; else { const hit = r.limbs.some((L) => L.type === scene && L.score > 0.26); far = hit ? r.far : own.length ? !far : far; } }
    // a doubtful arm: does the hand model see its hand?
    const arm = scene === 'none' && o.part === 'auto' && o.hands && hand ? r.limbs.find((L) => L.type === 'arm' && L.score > 0.28 && L.pts.wrist && !L.pts.wrist.inferred) : null;
    if (arm && ts - handAt > 300 && armHands(back, tick(), [{ px: arm.pts, scale: limbScale(arm) }], W, H).some((h) => handSeen(h, r, 0.18, W / H))) handAt = ts;
    decider.update({ parts: r, body: null, close: !r.full, hand: ts - handAt < 1500 }, o.part);
    // is there a whole person after all? ask the person model and the body model now and then, and check the answer close up
    if (o.part === 'auto' && (r.full || scene === 'none') && ts - askAt > (scene === 'none' ? 350 : 1200)) {
      askAt = ts; let some = scene === 'none';
      if (!some) { const q = await net.detect(back, W, H, null, { who: 'person' }); if (mine !== epoch || !running) return; if (q) { people = q; decider.update({ parts: q, body: null, hand: ts - handAt < 1500 }, o.part); some = personEvidence(q.evidence) >= 1; } }
      const lm = some ? askPose(back) : null;
      if (lm) { const q = await net.detect(back, W, H, bodyRegion(lm, W, H), { who: 'person' }); if (mine !== epoch || !running) return; if (q) { const body = verifyBody(lm, q, W / H); if (body.ratio < 0.5) bodyYes = 0; else if (scene !== 'none' && ++bodyYes < 2) askAt = ts - 800; // a limb is being shown: ask once more before changing over
        else { bodyYes = 0; q.body = body; for (let i = 0; i < 2; i++) decider.update({ parts: q, body }, o.part); parts = q; } } }
    }
    let want = scene === 'none' ? [] : r.limbs.filter((L) => L.type === scene && L.score > (o.part === 'auto' ? 0.26 : 0.2) && !(region && L.extent < 0.12 * region.w)).slice(0, region ? 1 : 2);
    if (want.length > 1) { const [A, B] = want, q = limbScale(A) / Math.max(1e-6, limbScale(B)); const weak = Object.values(B.pts).filter((p) => !p.inferred && p.s > 0.32).length < 2; if (weak || B.score < Math.max(0.4, 0.75 * A.score) || q > 2 || q < 0.5) want = [A]; } // a second limb has to be as clear, and about as large
    if (want.length > 1) pairAt = ts;
    limbT.update(want, ts); let tracks = limbT.tracks.filter((T) => T.type === scene && T.rank < 2 && (T.hits > 1 || o.part !== 'auto')).sort((a, b) => a.rank - b.rank);
    // two limbs only if both were seen in one look: otherwise the second is the same limb, read differently a moment ago
    if (tracks.length > 1 && ts - pairAt > 700) tracks = [tracks.reduce((a, b) => (b.t > a.t || (b.t === a.t && b.hits > a.hits) ? b : a))];
    let hands = null;
    if (scene === 'arm' && o.hands && hand && tracks.length) {
      hands = armHands(back, tick(), tracks, W, H).filter((h) => o.part === 'arm' || !r.full || handSeen(h, r, 0.18, W / H)); if (hands.length) handAt = ts;
      for (const h of hands || []) { // the hand model tells left from right better than the look of an arm does
        const near = tracks.filter((T) => T.px.wrist).sort((x, y) => Math.hypot(x.px.wrist.x - h.landmarks[0].x * W, x.px.wrist.y - h.landmarks[0].y * H) - Math.hypot(y.px.wrist.x - h.landmarks[0].x * W, y.px.wrist.y - h.landmarks[0].y * H))[0];
        const c = h.handedness?.[0]; if (near && c?.score > 0.8) limbT.vote(near, c.categoryName === 'Left' ? 'left' : 'right', 0.15);
      }
    }
    // the body that was in the picture just before knows which leg / arm this is …
    if (bodySeen && ts - bodySeen.ts < 1500) for (const T of tracks) if (!T.sure) { const s = sideFromBody(T, bodySeen.lm, W, H); if (s) limbT.vote(T, s, 0.6); }
    // … and with both legs in view the body model can be asked now and then
    if (scene === 'leg' && tracks.length > 1 && !tracks[0].sure && ts - sideAt > 600) {
      sideAt = ts; const lm = askPose(back); const s = lm ? tracks.slice(0, 2).map((T) => sideFromBody(T, lm, W, H)) : [];
      if (s[0] && s[1] && s[0] !== s[1]) { limbT.vote(tracks[0], s[0], 0.3); limbT.vote(tracks[1], s[1], 0.3); }
    }
    const g = fctx(); if (g) { const c = o.frameCanvas; if (c.width !== W || c.height !== H) { c.width = W; c.height = H; } g.drawImage(back, 0, 0, W, H); }
    const res = pipeline.process({ t: ts, width: W, height: H, landmarks: null, worldLandmarks: null, hands, face: null });
    count(ts); costMs = performance.now() - ts;
    Object.assign(res, { limbs: tracks, pose: null, head: null, jaw: null, faceLandmarks: null, framing: scene === 'none' ? 'none' : scene, detected: tracks.length > 0, confidence: tracks.length ? 1 : 0 });
    onResult?.(common(res, W, H));
  }

  function step() {
    schedule();
    if (busy || !pose || video.readyState < 2 || !video.videoWidth) return;
    if (!hasVFC && video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;
    const scene = sceneNow();
    if (net?.ok && (scene === 'arm' || scene === 'leg' || scene === 'none')) {
      if (net.busy) return; busy = true;
      limbStep(scene).then(() => { failed = 0; }, onError).finally(() => { busy = false; }); return;
    }
    busy = true;
    try {
      const ts = tick();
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
      const wantPose = scene === 'body', wantHand = o.hands && hand && scene !== 'face', wantFace = o.face && face && scene !== 'hand';
      let lm = null, wl = null;
      if (wantPose) {
        const pr = pose.detectForVideo(src, ts); lm = pr.landmarks?.[0] ?? null; wl = pr.worldLandmarks?.[0] ?? null;
        watchSpeed(performance.now() - t0);
      }
      // look again a few times per second whether this is still what is in the picture
      if (net?.ok && !net.busy && ts - netAt > (o.part !== 'auto' ? 700 : scene === 'body' && parts?.body?.ratio > 0.6 ? 500 : 170)) {
        netAt = ts; const mine = epoch, at = lm;
// not sure (any more)? then every other look asks for a single arm or leg
        const who = o.part !== 'auto' || (at && scene === 'body' && parts?.body?.ratio > 0.6) || bodyLooks++ % 2 === 0 ? 'person' : 'limb';
        net.detect(src, W, H, who === 'person' ? bodyRegion(at, W, H) : null, { who }).then((r) => { if (!r || mine !== epoch) return; if (who === 'limb') { decider.update({ parts: r, note: true }, o.part); return; } parts = r; if (scene === 'body') { parts.body = verifyBody(at, r, W / H); if (at && parts.body.ratio > 0.7) bodySeen = { lm: at, ts: performance.now() }; } decider.update({ parts: r, body: at ? parts.body : null }, o.part); });
      }
      const auto = o.part === 'auto' && parts && ts - (parts.at ?? 0) < FRESH_MS;
      const split = stagger && wantHand && wantFace; // alternate hands / face
      const runHand = wantHand && !(split && frameNo % 2 === 1), runFace = wantFace && !(split && frameNo % 2 === 0);
      if (runHand) {
        const isHand = (h) => { // a foot can look like a hand
          if (o.part !== 'auto' || !net?.ok) return true; const p = h.landmarks[0], size = Math.hypot(p.x - h.landmarks[9].x, p.y - h.landmarks[9].y);
          const atWrist = !!lm && [15, 16].some((i) => Math.hypot(lm[i].x - p.x, lm[i].y - p.y) < 1.2 * size); if (!auto) return atWrist;
          const R = parts.region; if (R && (p.x * W < R.x || p.x * W > R.x + R.w || p.y * H < R.y || p.y * H > R.y + R.h)) return atWrist; // not looked at there
          return verifyHand(h.landmarks, parts, W / H, atWrist && parts.body?.ratio > 0.5 ? 0.08 : 0.25);
        };
        const found = detectHands(src, ts, lm, W, H).filter(isHand).map((h) => tagHand(h, lm, ts));
        // a hand missed for a moment stays where its wrist goes instead of blinking
        for (const r of hands0) if (found.length < 2 && r.ref !== null && ts - r.ts < KEEP_MS && !found.some((q) => q.ref === r.ref) && lm) found.push(r);
        hands0 = found;
      } else if (!wantHand) hands0 = [];
      if (runFace) { const f = auto && parts.evidence.head < 0.25 ? null : detectFace(src, ts, lm, W, H); if (f) face0 = { f, ts, at: faceRef(lm) }; else if (face0 && ts - face0.ts > KEEP_MS) face0 = null; } else if (!wantFace) face0 = null;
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
      count(ts); if (auto && scene === 'body') res.verified = parts.body;
      onResult?.(common(res, W, H)); failed = 0;
    } catch (e) {
      onError(e);
    } finally { busy = false; }
  }

  const stop = () => { running = false; epoch++; parts = null; decider.reset(); limbT.reset(); if (hasVFC && vfcId) video.cancelVideoFrameCallback?.(vfcId); cancelAnimationFrame(rafId); };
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
      if (opts.part && opts.part !== prev.part) { epoch++; hands0 = []; face0 = null; parts = null; handSearch = 'crop'; stagger = false; costMs = 0; decider.reset(); limbT.reset(); }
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
    /** the user corrects left / right of the limb in view */
    setLimbSide(side) { const T = limbT.tracks.find((q) => q.rank === 0); if (T) limbT.setSide(T.id, side); },
    pipeline,
    dispose() { stop(); netLoading?.then((n) => n.dispose()).catch(() => { /* never loaded */ }); pose?.close(); hand?.close(); face?.close(); pose = hand = face = null; },
  };
}
