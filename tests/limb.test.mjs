// node tests/limb.test.mjs — arms / legs on their own: placement against the posed rig (ground truth),
// decoding of the part model's maps, tracking over time, scene decision. No model or browser needed.
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { createRig } from '../src/rig/anatomicalRig.js';
import { createImageAnchor } from '../src/rig/imageAnchor.js';
import { createLimbPlacer } from '../src/rig/limbPlace.js';
import { decode, CHANNELS, LENGTH } from '../src/tracking/limbDecode.js';
import { createLimbTracker, liftLimb, sideFromBody } from '../src/tracking/limbTrack.js';
import { createSceneDecider, verifyBody, verifyHand } from '../src/tracking/scene.js';
import { makeRng } from '../src/tracking/synth.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const rigData = JSON.parse(fs.readFileSync(path.join(ROOT, 'assets/rig.json'), 'utf8')); const buf = fs.readFileSync(path.join(ROOT, 'assets/skeleton.glb'));
const gltf = await new Promise((res, rej) => new GLTFLoader().parse(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), '', res, rej));
const rig = await createRig({ gltf, rigData, skin: false }); const anchor = createImageAnchor(rig), placer = createLimbPlacer({ rig, anchor });
let fails = 0; const check = (n, ok, d = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  — ' + d : ''}`); if (!ok) fails++; };
const rng = makeRng(11).uniform, U = (a, b) => a + (b - a) * rng(); const SFX = { left: 'L', right: 'R' };
const snap = (ids) => { rig.root.updateMatrixWorld(true); return Object.fromEntries(ids.map((id) => { const M = rig.segments[id].holder.matrixWorld.clone(); return [id, M]; })); };
const rotOf = (M) => { const q = new THREE.Quaternion(), p = new THREE.Vector3(), s = new THREE.Vector3(); M.decompose(p, q, s); return q; };
const pct = (a, p) => [...a].sort((x, y) => x - y)[Math.floor(a.length * p)];

// ---------------- 1. placement reproduces the posed skeleton ----------------
rig.root.matrixAutoUpdate = false; rig.root.matrix.identity();
for (const side of ['left', 'right']) {
  const x = SFX[side]; const e = { femur: [], tibia: [], foot: [], patella: [], humerus: [], ulna: [], radius: [] }, gap = [];
  for (let i = 0; i < 60; i++) {
    const limb = { shoulder: { elevation: U(5, 120), plane: U(-20, 100), axialRotation: U(-40, 40) }, elbow: { flexion: U(25, 120) }, forearm: { pronation: U(-85, 85) }, wrist: { flexion: U(-40, 40), ulnarDeviation: U(-10, 20) }, hip: { flexion: U(-5, 90), abduction: U(-5, 30), axialRotation: U(-30, 30) }, knee: { flexion: U(5, 110) }, ankle: { dorsiflexion: U(-30, 15), inversion: U(-8, 8) } };
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(U(-3, 3), U(-3, 3), U(-3, 3)));
    rig.setPose({ [side]: limb, root: { quaternion: q.toArray() } }, { useRoot: true, fast: true });
    const ids = ['femur', 'tibia', 'foot', 'patella', 'humerus', 'ulna', 'radius', 'hand'].map((b) => `${b}_${x}`); const gt = snap(ids);
    const at = (seg, rest) => new THREE.Vector3(...rest).applyMatrix4(gt[`${seg}_${x}`]); const c = (j) => rigData.joints[`${j}_${x}`].center;
    const P = { hip: at('femur', c('hip')), knee: at('femur', c('knee')), ankle: at('tibia', c('talocrural')), heel: at('foot', rigData.landmarks[`heel_${x}`]), toe: at('foot', rigData.landmarks[`toeTip_${x}`]),
      shoulder: at('humerus', c('glenohumeral')), elbow: at('humerus', c('humeroulnar')), wrist: at('radius', c('radiocarpal')) };
    const H = Array.from({ length: 21 }, () => [0, 0, 0]); H[0] = P.wrist.toArray(); for (const [k, j] of [[5, 'mcp2'], [9, 'mcp3'], [13, 'mcp4'], [17, 'mcp5']]) H[k] = at('hand', c(j)).toArray();
    for (const k of [6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]) { const m = 4 * Math.floor((k - 1) / 4) + 1; H[k] = H[m].map((v, d) => v + (v - H[0][d]) * 0.25 * (k - m)); } for (const k of [1, 2, 3, 4]) H[k] = H[0].map((v, d) => v + (H[5][d] - v) * 0.2 * k);
    rig.setPose({}, { useRoot: false, fast: true }); anchor.begin(); placer.leg(side, P); placer.arm(side, P, H); const got = snap(ids);
    for (const b of Object.keys(e)) e[b].push(rotOf(gt[`${b}_${x}`]).angleTo(rotOf(got[`${b}_${x}`])) * 180 / Math.PI);
    gap.push(new THREE.Vector3(...c('talocrural')).applyMatrix4(got[`tibia_${x}`]).distanceTo(new THREE.Vector3(...c('talocrural')).applyMatrix4(got[`foot_${x}`])) * 1000);
  }
  const lim = { femur: 16, tibia: 16, foot: 14, patella: 22, humerus: 16, ulna: 16, radius: 25 };
  for (const [b, a] of Object.entries(e)) check(`${side} ${b}: orientation as in the posed skeleton (median < ${lim[b]}°)`, pct(a, 0.5) < lim[b], `median ${pct(a, 0.5).toFixed(1)}°, 90 % ${pct(a, 0.9).toFixed(1)}°`);
  check(`${side} ankle: shin and foot stay together (< 5 mm)`, pct(gap, 0.95) < 5, `${pct(gap, 0.95).toFixed(1)} mm`);
}

// ---------------- 2. decoding ----------------
const KPI = { head: 0, shoulder: 1, elbow: 2, wrist: 3, hand: 4, hip: 5, knee: 6, ankle: 7, heel: 8, toe: 9 }, BI = { ua: 10, fa: 11, hd: 12, th: 13, sh: 14, ft: 15, tr: 16 };
function maps(h, w, kps, bones, { left = 0.9, z = {} } = {}) {
  const raw = new Float32Array(CHANNELS * h * w).fill(-6); for (let c = 17; c < 23; c++) raw.fill(0, c * h * w, (c + 1) * h * w); const L = Math.log(left / (1 - left)); raw.fill(L, 23 * h * w);
  for (const [k, x, y, s = 0.9] of kps) for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) { const p = Math.max(0.002, s * Math.exp(-((i + 0.5 - x) ** 2 + (j + 0.5 - y) ** 2) / 4.5)); const o = KPI[k] * h * w + j * w + i; raw[o] = Math.max(raw[o], Math.log(p / (1 - p))); }
  for (const [b, x0, y0, x1, y1] of bones) for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) { const dx = x1 - x0, dy = y1 - y0, t = Math.min(1, Math.max(0, ((i + 0.5 - x0) * dx + (j + 0.5 - y0) * dy) / (dx * dx + dy * dy))); if (Math.hypot(i + 0.5 - x0 - t * dx, j + 0.5 - y0 - t * dy) < 3) { raw[BI[b] * h * w + j * w + i] = 3; if (z[b] !== undefined && b !== 'tr') raw[(17 + BI[b] - 10) * h * w + j * w + i] = Math.atanh(z[b]); } }
  return raw;
}
const footOnly = maps(64, 40, [['ankle', 20, 30], ['heel', 18, 34], ['toe', 27, 14]], [['ft', 18, 34, 27, 14], ['sh', 20, 30, 8, 63]], { z: { sh: 0.3 } });
{
  const d = decode(footOnly, 64, 40); const L = d.limbs[0];
  check('foot alone: one leg, no arm', d.limbs.length === 1 && L.type === 'leg', d.limbs.map((q) => q.type).join());
  check('foot alone: ankle, heel and toe found, shin continued to the picture edge', L.pts.ankle && L.pts.heel && L.pts.toe && L.pts.knee?.inferred && L.pts.knee.y > 52, JSON.stringify(L.pts.knee && [L.pts.knee.x.toFixed(1), L.pts.knee.y.toFixed(1), L.pts.knee.cut]));
  check('left-ness read from the map', L.left > 0.8, L.left.toFixed(2));
  const a = decode(maps(48, 48, [['elbow', 10, 40], ['wrist', 24, 20], ['hand', 28, 13]], [['fa', 10, 40, 24, 20], ['hd', 24, 20, 28, 13]]), 48, 48);
  check('forearm and hand: one arm with elbow, wrist, hand', a.limbs.length === 1 && a.limbs[0].type === 'arm' && ['elbow', 'wrist', 'hand'].every((k) => a.limbs[0].pts[k]));
  const two = decode(maps(48, 48, [['knee', 14, 10], ['ankle', 12, 34], ['knee', 34, 10], ['ankle', 36, 34]], [['sh', 14, 10, 12, 34], ['sh', 34, 10, 36, 34]]), 48, 48);
  { const dup = decode(maps(64, 40, [['ankle', 20, 30], ['heel', 18, 34], ['toe', 27, 14], ['toe', 25, 18, 0.3], ['heel', 20, 31, 0.3]], [['ft', 18, 34, 27, 14]]), 64, 40); check('weak extra joints on the same foot do not make a second foot', dup.limbs.length === 1, String(dup.limbs.length)); }
  check('two shins: joints are not crossed over', two.limbs.length === 2 && two.limbs.every((q) => Math.abs(q.pts.knee.x - q.pts.ankle.x) < 4));
  check('empty picture: nothing', decode(maps(48, 48, [], []), 48, 48).limbs.length === 0);
}

// ---------------- 3. tracking and lifting ----------------
{
  const T = createLimbTracker(); const mk = (dx) => ({ type: 'leg', left: 0.2, score: 0.8, z: { sh: 0, ft: 0 }, pts: { knee: { x: 300 + dx, y: 200, s: 0.9 }, ankle: { x: 300 + dx, y: 200 + 0.374 * 1000, s: 0.9 }, heel: { x: 280 + dx, y: 620, s: 0.8 }, toe: { x: 280 + dx + 230, y: 620, s: 0.8 } } });
  let t = 0; for (let i = 0; i < 30; i++) T.update([mk(i * 3)], t += 50); const k = T.tracks[0];
  check('limb keeps its identity while moving', T.tracks.length === 1 && k.hits === 30); check('side follows the votes', k.side === 'right' && k.sure, `${k.left.toFixed(2)}`);
  T.setSide(k.id, 'left'); for (let i = 0; i < 10; i++) T.update([mk(90 + i * 3)], t += 50); check('side chosen by the user stays', T.tracks[0].side === 'left');
  const f = 900, p = liftLimb(T.tracks[0], { f, cx: 360, cy: 640 }); const L = Math.hypot(...[0, 1, 2].map((i) => p.knee[i] - p.ankle[i]));
  check('lifted shin has its natural length (±6 %)', Math.abs(L / LENGTH.sh - 1) < 0.06, `${(L * 100).toFixed(1)} cm`); const d = -p.ankle[2]; check('distance follows from the size (±8 %)', Math.abs(d / 0.9 - 1) < 0.08, `${d.toFixed(2)} m`);
  { const S = createLimbTracker(); const u = { ...mk(0), left: 0.5 }; S.update([u], 0); S.update([u], 50); check('no evidence for a side → said so', S.tracks[0].sure === false); S.vote(S.tracks[0], 'left', 0.6); check('one clear hint is enough', S.tracks[0].sure && S.tracks[0].side === 'left');
    const lm = Array.from({ length: 33 }, () => ({ x: 0, y: 0, visibility: 0 })); for (const [i, x, y] of [[25, 0.42, 0.16], [27, 0.42, 0.45], [26, 0.75, 0.16], [28, 0.75, 0.45]]) lm[i] = { x, y, visibility: 0.9 }; check('side taken over from the body seen before', sideFromBody(S.tracks[0], lm, 720, 1280) === 'left');
    S.setSide(S.tracks[0].id, 'right'); S.update([], 1000); S.update([{ ...u }], 3000); check('the side set by the user survives a short absence', S.tracks[0].side === 'right' && S.tracks[0].sure); }
  { const S = createLimbTracker(); let q = 0; const pt = (i, x) => { const L = mk(0); L.pts.toe.x += x; for (const k of Object.keys(L.pts)) L.pts[k].x += i * 40; return L; }; // 0.8 m/s, toe peak flips by 0.2 m every other frame
    let worst = 0, prev = null; for (let i = 0; i < 40; i++) { S.update([pt(i, i % 2 ? 200 : 0)], q += 50); const k = S.tracks[0].px, d = k.toe.x - k.ankle.x; if (i > 5 && prev !== null) worst = Math.max(worst, Math.abs(d - prev)); prev = d; } check('a joint with two candidates does not flicker while the limb moves', S.tracks.length === 1 && worst < 45, worst.toFixed(0) + ' px'); }
  T.update([], t += 200); check('short gap is bridged', T.tracks.length === 1); T.update([], t += 400); check('gone after a longer gap', T.tracks.length === 0);
}

// ---------------- 4. what is in the picture ----------------
{
  const norm = (d, h, w) => ({ ...d, peaks: Object.fromEntries(Object.entries(d.peaks).map(([k, v]) => [k, v.map((p) => ({ x: p.x / w, y: p.y / h, s: p.s }))])) });
  const foot = norm(decode(footOnly, 64, 40), 64, 40); const D = createSceneDecider(); D.update({ parts: foot, body: null }); check('one look shows nothing yet', D.update({ parts: foot, body: null }) === 'none'); check('foot alone → 脚', D.update({ parts: foot, body: null }) === 'leg', D.current);
  { const armish = { ...foot, limbs: foot.limbs.map((l) => ({ ...l, type: 'arm' })) }; const M = createSceneDecider(); let bad = 0; for (let i = 0; i < 16; i++) if (M.update({ parts: i % 2 ? armish : foot, body: null }) === 'arm') bad++; check('looks that contradict each other never bring up an arm on a foot', bad === 0, M.current);
    const K = createSceneDecider(); for (let i = 0; i < 6; i++) K.update({ parts: foot, body: null }); bad = 0; for (let i = 0; i < 4; i++) if (K.update({ parts: armish, body: null }) !== 'leg') bad++; check('a few wrong looks do not change a leg into an arm', bad === 0, K.current);
    const arm = { ...armish, evidence: { ...foot.evidence, wrist: 0.7, hand: 0.6, elbow: 0.6, ankle: 0, heel: 0, toe: 0, fa: 0.1, sh: 0, ft: 0 }, limbs: foot.limbs.slice(0, 1).map((l) => ({ ...l, type: 'arm', score: 0.7 })) }; let k = 0; while (k < 30 && K.update({ parts: arm, body: null }) !== 'arm') k++; check('a real arm takes over within about a second', k < 12, k + ' looks'); }
  { const F = createSceneDecider(), far = { ...foot, far: true }; for (let i = 0; i < 6; i++) F.update({ parts: i % 2 ? far : foot, body: null }); let lost = 0; for (let i = 0; i < 30; i++) if (F.update({ parts: far, body: null }) !== 'leg') lost++; check('a leg followed from farther away only is not dropped', lost === 0, lost + ' of 30'); }
  { const W = createSceneDecider(), nothing = { limbs: [], evidence: Object.fromEntries(Object.keys(foot.evidence).map((k) => [k, 0])), peaks: {}, who: 'limb' }; const fist = { ...nothing, who: 'person', evidence: { ...nothing.evidence, wrist: 0.6, hand: 0.6, hd: 0.1 }, limbs: [{ type: 'arm', score: 0.6 }] };
    for (let i = 0; i < 8; i++) W.update({ parts: i % 2 ? fist : nothing, body: null }); check('a hand on its own is known from the person model', W.current === 'hand', W.current); const sole = { ...nothing, evidence: { ...nothing.evidence, ft: 0.3 } }; const V = createSceneDecider(); for (let i = 0; i < 8; i++) V.update({ parts: i % 2 ? fist : sole, body: null }); check('… unless the limb model sees a foot there', V.current === 'none', V.current); }
  // the hand model claims a hand on that foot
  const claim = Array.from({ length: 21 }, () => ({ x: 0.55, y: 0.35 })); claim[0] = { x: 0.5, y: 0.48 }; claim[9] = { x: 0.6, y: 0.33 }; check('a "hand" on a foot is rejected', !verifyHand(claim, foot, 40 / 64));
  // the body model claims a whole person on that foot
  const lm = Array.from({ length: 33 }, (_, i) => ({ x: 0.3 + 0.02 * (i % 7), y: 0.1 + 0.025 * i, visibility: 0.95 })); check('a "person" on a foot is not confirmed', verifyBody(lm, foot, 40 / 64).ratio < 0.3, verifyBody(lm, foot, 40 / 64).ratio.toFixed(2));
  const person = norm(decode(maps(64, 40, [['head', 20, 8], ['shoulder', 13, 16], ['shoulder', 27, 16], ['hip', 15, 34], ['hip', 25, 34], ['knee', 15, 46], ['knee', 25, 46]], [['tr', 20, 16, 20, 34], ['th', 15, 34, 15, 46], ['th', 25, 34, 25, 46]]), 64, 40), 64, 40);
  const lp = Array.from({ length: 33 }, () => ({ x: 0.5, y: 2, visibility: 0 })); const put = (i, x, y) => { lp[i] = { x: x / 40, y: y / 64, visibility: 0.95 }; }; [[0, 20, 9], [2, 21, 8], [5, 19, 8], [7, 22, 8], [8, 18, 8], [11, 27, 16], [12, 13, 16], [23, 25, 34], [24, 15, 34], [25, 25, 46], [26, 15, 46]].forEach((a) => put(...a));
  const body = verifyBody(lp, person, 40 / 64); check('a real person is confirmed', body.ratio > 0.95 && body.head === true, body.ratio.toFixed(2)); const E = createSceneDecider(); E.update({ parts: person, body }); check('person → 全身', E.update({ parts: person, body }) === 'body', E.current);
  const no = { ratio: 0, claimed: 8, joints: {} }; E.update({ parts: foot, body: no }); check('an odd frame does not switch the scene', E.current === 'body'); for (let i = 0; i < 5; i++) E.update({ parts: foot, body: no }); check('then it does', E.current === 'leg', E.current);
  { const G = createSceneDecider(); for (let i = 0; i < 2; i++) G.update({ parts: person, body }); for (let i = 0; i < 3; i++) G.update({ parts: foot, body: null }); check('body tracker finds nobody and a leg is there → quickly', G.current === 'leg', G.current); }
  check('a part chosen by the user always wins', E.update({ parts: person, body }, 'arm') === 'arm');
}
console.log(fails ? `\n${fails} FAILED` : '\nALL PASS'); process.exit(fails ? 1 : 0);
