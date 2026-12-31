// =====================================================================
//  overlay.js — one tracker result → the skeleton lying on the picture
//
//  Uses one perspective camera for every framing (full body … hand):
//    1. dims → bone lengths (only when they really changed), pose → forward kinematics
//    2. where the body is: distance from its apparent size, position from hips or shoulders
//    3. every visible joint pinned to its place in the picture (src/rig/imageAnchor.js)
//    4. head on the face, hands on their landmarks, both slid along the viewing ray to the
//       depth of the neck / wrist (size × distance is what the picture fixes, so the image of
//       the bones does not change, but skull and hands connect to the body in 3-D)
//    5. parts that are not in the picture are hidden
//
//  No DOM: tests/anchor.test.mjs runs it in node.
// =====================================================================
import * as THREE from 'three';
import { createImageAnchor } from '../rig/imageAnchor.js';
import { createLimbPlacer } from '../rig/limbPlace.js';
import { liftLimb } from '../tracking/limbTrack.js';
import { landmarkOk } from '../tracking/closeup.js';
import { OneEuroFilter } from '../tracking/filters.js';

const LUMBAR = ['L5', 'L4', 'L3', 'L2', 'L1'];
const FINGERS = ['thumbMeta', 'thumbProx', 'thumbDist', ...['index', 'middle', 'ring', 'little'].flatMap((f) => [`${f}Prox`, `${f}Mid`, `${f}Dist`])];
const HAND_SEGS = ['carpalsProximal', 'hand', ...FINGERS];
const LM = { left: { x: 'L', sh: 11, el: 13, wr: 15, hip: 23, kn: 25, an: 27 }, right: { x: 'R', sh: 12, el: 14, wr: 16, hip: 24, kn: 26, an: 28 } };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (v, a, b) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

export function createOverlay({ rig }) {
  const anchor = createImageAnchor(rig), placer = createLimbPlacer({ rig, anchor });
  const ALL = rig.order.map((q) => q.id);
  let agree, trunk, seen, vis, shown, lastT, dims, depthF, depthKind;
  function reset() { agree = new Float64Array(33).fill(1); trunk = 1; seen = new Float64Array(33); vis = new Float64Array(33); shown = {}; lastT = undefined; depthF = new OneEuroFilter({ minCutoff: 0.8, beta: 6, dCutoff: 1 }); depthKind = null; }
  reset();

  /** bone lengths: rescale only for a change you could see (> 1.5 % in any segment) */
  function applyDims(d, light = true) {
    if (!d) return;
    if (dims && Object.keys(d).every((k) => Math.abs(d[k] - dims[k]) < 0.015 * Math.abs(dims[k]))) return;
    dims = { ...d }; rig.scaleToDims(dims, { light });
  }

  /** on/off with hysteresis, so bones do not flicker at the picture edge */
  const latch = (key, v) => (shown[key] = v > (shown[key] ? 0.3 : 0.55));

  /** arms / legs on their own: every bone straight onto its joints, nothing else is drawn */
  function solveLimbs(res) {
    const W = res.width, H = res.height, fovY = res.camera?.fovY ?? 55, f = (H / 2) / Math.tan(fovY * Math.PI / 360);
    rig.setPose({}, { useRoot: false, fast: true }); anchor.begin(); const on = new Set(), taken = new Set();
    for (const L of res.limbs) {
      const key = L.type + L.side; if (taken.has(key)) continue; taken.add(key);
      const p3 = liftLimb(L, { f, cx: W / 2, cy: H / 2 }); if (!p3) continue;
      const p = Object.fromEntries(Object.entries(p3).map(([k, v]) => [k, new THREE.Vector3(...v)]));
      if (L.type === 'leg') { placer.leg(L.side, p).forEach((id) => on.add(id)); continue; }
      let hand = null;
      if (L.px.wrist) { // finger landmarks belonging to this wrist, slid along the viewing ray to its depth
        const d = (h) => Math.hypot(h.landmarks2D[0].x * W - L.px.wrist.x, h.landmarks2D[0].y * H - L.px.wrist.y);
        const h = (res.hands || []).filter((q) => q.cameraPoints).sort((a, b) => d(a) - d(b))[0];
        if (h && d(h) < 0.16 * L.scale) {
          const at = [h.landmarks2D[0].x * W, h.landmarks2D[0].y * H], D = -p.wrist.z; p.wrist.set((at[0] - W / 2) * D / f, -(at[1] - H / 2) * D / f, -D); // the hand model sees the wrist best
          const s = D / -h.cameraPoints[0][2]; hand = h.cameraPoints.map((q) => q.map((v) => v * s));
        }
      }
      placer.arm(L.side, p, hand).forEach((id) => on.add(id));
    }
    return { mode: on.size ? 'persp' : 'none', T: new THREE.Vector3(), fovY, framing: res.framing, hidden: ALL.filter((id) => !on.has(id)), exempt: new Set(on), handsShown: {}, confidence: null };
  }

  function solve(res) {
    if (res.limbs) return res.limbs.length ? solveLimbs(res) : { mode: 'none', framing: res.framing };
    applyDims(res.dims);
    const t = (res.t ?? 0) / 1000; const dt = lastT === undefined ? 1 : clamp(t - lastT, 0.001, 1); lastT = t;
    const lm2 = res.landmarks2D, n = lm2?.normalized; const W = lm2?.width ?? res.width ?? 640, H = lm2?.height ?? res.height ?? 480;
    const fovY = res.camera?.fovY ?? 55, f = (H / 2) / Math.tan(fovY * Math.PI / 360), cx = W / 2, cy = H / 2;
    // how surely each body point is in the picture (rises in ≈ 0.1 s, falls in ≈ 0.2 s)
    for (let i = 0; i < 33; i++) {
      const l = n?.[i]; const v = l && landmarkOk(l, 0, 0.01) ? smooth(Math.min(l.visibility ?? 1, l.presence ?? 1), 0.1, 0.35) : 0;
      seen[i] += (v - seen[i]) * (1 - Math.exp(-dt / (v > seen[i] ? 0.05 : 0.1)));
      vis[i] += ((l ? Math.min(l.visibility ?? 1, l.presence ?? 1) : 0) - vis[i]) * (1 - Math.exp(-dt / 0.15));
    }
    // a body part is drawn only where the part model finds it too (averaged over ≈ 0.7 s: a single miss does not matter)
    const V = res.verified; const calm = 1 - Math.exp(-dt / 0.7);
    for (let i = 0; i < 33; i++) { const c = V?.joints?.[i]; agree[i] += ((c === undefined ? 1 : c > 0.08 ? 1 : 0) - agree[i]) * calm; if (agree[i] < 0.45) seen[i] = Math.min(seen[i], 0.2); }
    trunk += ((!V || V.trunk ? 1 : 0) - trunk) * calm;
    const framing = res.framing || 'none';
    const hands = (res.hands || []).filter((h) => h.cameraPoints);
    const handOnly = framing === 'hand' || (!res.pose && !res.head && hands.length > 0);
    if (!res.detected || (!res.pose && !res.head && !hands.length)) return { mode: 'none', framing };

    rig.setPose(res.pose || {}, { useRoot: true, fast: true });
    anchor.begin();
    const px = lm2?.pixels; const w = (i) => (px ? seen[i] : 0);
    const T = new THREE.Vector3(); const head = handOnly ? null : res.head;
    const shoulders = !handOnly && w(11) > 0.5 && w(12) > 0.5, hips = !handOnly && w(23) > 0.5 && w(24) > 0.5;
    const mid = (a, b) => [(px[a][0] + px[b][0]) / 2, (px[a][1] + px[b][1]) / 2];
    const both = (a) => anchor.position(`${a}_L`).add(anchor.position(`${a}_R`)).multiplyScalar(0.5);

    // ---------- 2. distance and position of the body ----------
    let anchored = false;
    if (shoulders || (hips && w(25) > 0.5 && w(26) > 0.5)) {
      const ref = hips ? both('femur') : both('humerus'), uv = hips ? mid(23, 24) : mid(11, 12);
      let D = null; const kind = hips ? 'hips' : 'shoulders';
      const al = res.alignment;
      if (hips && al?.valid && al.nFit >= 3) D = -(al.perspective.position[2] + ref.z);
      else {
        const a = anchor.position('humerus_L'), b = anchor.position('humerus_R'); const dpx = Math.hypot(px[11][0] - px[12][0], px[11][1] - px[12][1]);
        const Dsh = dpx > 4 ? f * Math.hypot(a.x - b.x, a.y - b.y) / dpx : null;
        // the face gives the distance too; shoulders that disagree wildly are occluded or guessed
        const Dhead = head ? -head.ao[2] / (head.depthScale || 1) + (anchor.position('skull').z - ref.z) : null;
        D = Dsh && Dhead ? (Dsh / Dhead > 0.6 && Dsh / Dhead < 1.5 ? Dsh : Dhead) : Dsh ?? Dhead;
      }
      if (D > 0.12) {
        if (kind !== depthKind || dt > 0.5) depthF.reset(); depthKind = kind;
        D = Math.exp(depthF.filter(Math.log(D), t));
        T.set((uv[0] - cx) * D / f - ref.x, -(uv[1] - cy) * D / f - ref.y, -D - ref.z); anchored = true;
      }
    }
    if (!anchored && head) T.fromArray(head.ao).multiplyScalar(1 / (head.depthScale || 1)).sub(anchor.position('skull'));
    else if (!anchored && !handOnly && res.alignment?.valid && res.pose) { T.fromArray(res.alignment.perspective.position); anchored = true; }
    const local = (p, s = 1) => [p[0] * s - T.x, p[1] * s - T.y, p[2] * s - T.z];

    // ---------- 3. joints ----------
    const wrist = {}; const bySide = {};
    for (const h of hands) { bySide[h.side] = h; if (h.matched && !handOnly) wrist[h.side] = [h.landmarks2D[0].x * W, h.landmarks2D[0].y * H]; }
    if (anchored) anchor.body({ T, f, cx, cy, px: (i) => px[i], w, wrist }, { hips });

    // ---------- 4. head and hands ----------
    if (head) {
      const s = clamp(-(anchor.position('skull').z + T.z) / -head.ao[2], 0.7, 1.6);
      // The face tracker measures the head size well. The few face points of the body tracker do not
      // (least of all in profile): then the skull keeps about its natural size, centred on the face.
      const size = head.source === 'face' ? clamp(s, 0.75, 1.45) : clamp(s, 0.95, 1.12);
      const c = new THREE.Vector3(0.0068, 0.035, 0.09).applyQuaternion(new THREE.Quaternion(...head.quaternion)); // middle of the face
      const ao = new THREE.Vector3(...head.ao).add(c).multiplyScalar(s).addScaledVector(c, -size).sub(T);
      anchor.head({ ao, quaternion: head.quaternion, scale: size });
    }
    const handsShown = {};
    for (const [side, h] of Object.entries(bySide)) {
      const L = LM[side]; const armSeen = !handOnly && h.matched && anchored && w(L.el) > 0.4;
      let s = 1;
      if (armSeen) s = clamp(-(anchor.position(`carpalsProximal_${L.x}`).z + T.z) / -h.cameraPoints[0][2], 0.55, 1.8);
      anchor.hand(side, h.cameraPoints.map((p) => local(p, s)), !armSeen);
      handsShown[side] = { forearm: !armSeen };
    }

    // ---------- 5. what is in the picture ----------
    const hidden = []; const hide = (ids, x) => { for (const b of ids) hidden.push(x ? `${b}_${x}` : b); };
    const bodyOn = trunk > 0.4 && latch('body', anchored && !handOnly ? Math.max(w(11), w(12)) : 0);
    const pelvisOn = anchored && latch('pelvis', hips ? 1 : bodyOn ? Math.max(w(23), w(24)) : 0);
    const headOn = !handOnly && (!!head || (bodyOn && w(0) > 0.3));
    if (!headOn) hide(['skull', 'C1', 'C2', 'C3', 'C4']);
    if (!bodyOn) hide(['thorax', ...(headOn ? [] : ['C5', 'C6', 'C7'])]);
    if (!pelvisOn) hide(['pelvis', ...LUMBAR]);
    for (const [side, L] of Object.entries(LM)) {
      const hs = handsShown[side];
      if (!bodyOn) hide(['clavicle', 'scapula', 'humerus'], L.x);
      const fore = hs?.forearm || (bodyOn && latch(`el${L.x}`, w(L.el)));
      if (!fore) hide(['ulna', 'radius'], L.x);
      if (!hs && !(fore && latch(`wr${L.x}`, w(L.wr)))) hide(HAND_SEGS, L.x);
      const thigh = pelvisOn, shank = thigh && latch(`kn${L.x}`, w(L.kn));
      if (!thigh) hide(['femur'], L.x); if (!shank) hide(['patella', 'tibia'], L.x);
      if (!(shank && latch(`an${L.x}`, w(L.an)))) hide(['talus', 'foot'], L.x);
    }
    const exempt = new Set(Object.entries(handsShown).flatMap(([sd, h]) => [...HAND_SEGS, ...(h.forearm ? ['ulna', 'radius'] : [])].map((b) => `${b}_${LM[sd].x}`)));
    // Faint bones = the joint itself is hidden in the picture. (Not: "axial rotation unknown", which
    // is true of every straight arm and used to make well-tracked arms almost disappear.)
    const confidence = {};
    for (const [side, L] of Object.entries(LM)) Object.assign(confidence, { [`${side}.shoulder`]: vis[L.sh], [`${side}.elbow`]: vis[L.el], [`${side}.forearm`]: Math.min(vis[L.el], vis[L.wr]), [`${side}.wrist`]: vis[L.wr],
      [`${side}.hip`]: vis[L.hip], [`${side}.knee`]: vis[L.kn], [`${side}.ankle`]: vis[L.an] });
    return { mode: 'persp', T, fovY, framing, hidden, exempt, handsShown, confidence };
  }

  return { solve, reset, applyDims, setDims: (d) => { dims = null; applyDims(d, false); }, anchor };
}
