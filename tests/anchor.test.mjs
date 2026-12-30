// node tests/anchor.test.mjs — bones pinned to the picture (overlay.js + imageAnchor.js), crops for
// small hands / faces (roi.js), light field and hints (viewfinder.js). Synthetic frames.
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { createRig } from '../src/rig/anatomicalRig.js';
import { anatomicalPose } from '../src/shared/conventions.js';
import { synthesizeFrame, makeRng } from '../src/tracking/synth.js';
import { createPipeline } from '../src/tracking/pipeline.js';
import { createOverlay } from '../src/app/overlay.js';
import { handRois, layoutHandTiles, unmapLandmarks, dedupeHands, faceRoi, bodyScalePx } from '../src/tracking/roi.js';
import { fieldOf, describe, coach } from '../src/app/viewfinder.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const rigData = JSON.parse(fs.readFileSync(path.join(ROOT, 'assets/rig.json'), 'utf8')); const buf = fs.readFileSync(path.join(ROOT, 'assets/skeleton.glb'));
const gltf = await new Promise((res, rej) => new GLTFLoader().parse(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), '', res, rej));
const rig = await createRig({ gltf, rigData, skin: false });
let fails = 0; const check = (n, ok, d = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${n}${d ? '  — ' + d : ''}`); if (!ok) fails++; };

const W = 720, H = 1280;
const JOINTS = [['humerus_L', 11], ['humerus_R', 12], ['ulna_L', 13], ['ulna_R', 14], ['femur_L', 23], ['femur_R', 24], ['tibia_L', 25], ['tibia_R', 26], ['talus_L', 27], ['talus_R', 28]];
const limb = (o) => ({ ...anatomicalPose().left, ...o });
const POSES = {
  standing: {}, 'arms raised': { left: limb({ shoulder: { elevation: 130, plane: 20, axialRotation: 0 } }), right: limb({ shoulder: { elevation: 95, plane: 0, axialRotation: 0 }, elbow: { flexion: 60 } }) },
  squat: { spine: { flexion: 25, lateralBend: 0, axialRotation: 0 }, left: limb({ hip: { flexion: 85, abduction: 12, axialRotation: 0 }, knee: { flexion: 95 } }), right: limb({ hip: { flexion: 85, abduction: 12, axialRotation: 0 }, knee: { flexion: 95 } }) },
  'side bend': { spine: { flexion: 5, lateralBend: 25, axialRotation: 15 } },
};
function solve(pose, { bias = 0, n = 25, rng = makeRng(3), ...o } = {}) {
  const pl = createPipeline({}), ov = createOverlay({ rig }); let res, v, fr;
  for (let i = 0; i < n; i++) {
    fr = synthesizeFrame(pose, { width: W, height: H, camDistance: 3, center: [0.5, 0.5], noise: 0.004, pixelNoise: 0.5, rng, ...o });
    // real footage: the 3-D landmarks disagree with the picture by several cm — reproduce that
    if (bias) fr.worldLandmarks.forEach((l, k) => { if (k > 12) { l.x += bias * Math.sin(k * 2.1); l.y += bias * Math.cos(k * 1.3); l.z += bias * Math.sin(k); } });
    res = pl.process({ t: i * 33, width: W, height: H, landmarks: fr.landmarks, worldLandmarks: fr.worldLandmarks, hands: fr.hands }); res.width = W; res.height = H; v = ov.solve(res);
  }
  const f = (H / 2) / Math.tan(v.fovY * Math.PI / 360); const inv = rig.root.matrixWorld.clone(); rig.root.updateMatrixWorld(true); inv.copy(rig.root.matrixWorld).invert();
  const local = (id) => new THREE.Vector3().setFromMatrixPosition(rig.segments[id].group.matrixWorld).applyMatrix4(inv);
  const px = (id) => { const p = local(id).add(v.T); return [W / 2 + f * p.x / -p.z, H / 2 - f * p.y / -p.z]; };
  return { res, v, fr, local, px, cm: 100 * -v.T.z / f };
}
for (const [name, p] of Object.entries(POSES)) for (const bias of [0, 0.05]) {
  const r = solve({ ...anatomicalPose(), ...p }, { bias });
  const e = JOINTS.map(([id, i]) => { const q = r.px(id), t = r.res.landmarks2D.pixels[i]; return Math.hypot(q[0] - t[0], q[1] - t[1]) * r.cm; });
  check(`${name}${bias ? ' (3-D landmarks off by 5 cm)' : ''}: joints lie on the picture (max < 1.5 cm)`, Math.max(...e) < 1.5, `max ${Math.max(...e).toFixed(2)} cm`);
  const len = (a, b) => r.local(a).distanceTo(r.local(b)); const L = [['humerus_L', 'ulna_L', 'upperArm'], ['femur_L', 'tibia_L', 'thigh'], ['tibia_L', 'talus_L', 'shank'], ['femur_R', 'tibia_R', 'thigh']].map(([a, b, k]) => len(a, b) / r.res.dims[k]);
  check(`${name}${bias ? ' (…)' : ''}: bone lengths stay plausible (0.8–1.25 ×)`, L.every((k) => k > 0.8 && k < 1.25), L.map((k) => k.toFixed(2)).join(' '));
}
{ // chains stay connected: child joint of every pinned bone is where the next bone starts
  const r = solve({ ...anatomicalPose(), ...POSES.squat }, { bias: 0.05 });
  const gap = (id) => { const s = rig.segments[id], p = rig.segments[s.parent]; return s.basePos.clone().applyMatrix4(p.group.matrixWorld).distanceTo(new THREE.Vector3().setFromMatrixPosition(s.group.matrixWorld)) * 1000; };
  const g = ['ulna_L', 'ulna_R', 'tibia_L', 'tibia_R', 'carpalsProximal_L', 'talus_L', 'talus_R', 'femur_L', 'femur_R'].map(gap);
  check('joints do not come apart (< 12 mm between neighbouring bones)', Math.max(...g) < 12, `${g.map((x) => x.toFixed(1)).join(' ')} mm`); void r;
}
{ // rescaling must be cheap: it used to freeze the picture for ≈ 90 ms again and again
  const t = performance.now(); for (let i = 0; i < 20; i++) rig.scaleToDims({ ...rigData.dims, upperArm: 0.27 + i * 0.002 }, { light: true }); const ms = (performance.now() - t) / 20;
  check('camera-mode rescale takes < 12 ms', ms < 12, `${ms.toFixed(1)} ms`);
}
{ // crops
  const fr = synthesizeFrame(anatomicalPose(), { width: W, height: H, camDistance: 4, center: [0.5, 0.5] }); const rois = handRois(fr.landmarks, W, H);
  check('one crop per visible wrist, about 2–3 hand lengths wide', rois.length === 2 && rois.every((r) => r.size / bodyScalePx(fr.landmarks, W, H) > 0.35 && r.size / bodyScalePx(fr.landmarks, W, H) < 0.6));
  const { tiles } = layoutHandTiles(rois, 256); const h = fr.hands[0]; const side = h.handedness[0].categoryName.toLowerCase(); const t = tiles.find((q) => (side === 'left') === (q.dx === 0));
  const inTile = h.landmarks.map((l) => ({ x: (t.dx + (l.x * W - t.sx) * t.dw / t.sw) / 512, y: (l.y * H - t.sy) * t.dh / t.sh / 256, z: 0 }));
  const back = unmapLandmarks(inTile, tiles, 512, 256, W, H); const e = Math.max(...back.map((l, i) => Math.hypot((l.x - h.landmarks[i].x) * W, (l.y - h.landmarks[i].y) * H)));
  check('crop → frame mapping is exact', e < 1e-6, `${e.toExponential(1)} px`);
  check('hands close together share one crop', layoutHandTiles([{ ...rois[0], cx: 300, cy: 500 }, { ...rois[1], cx: 330, cy: 510 }]).tiles.length === 1);
  check('the same hand found in both crops is reported once', dedupeHands([h, { ...h, landmarks: h.landmarks.map((l) => ({ ...l, x: l.x + 0.002 })) }], W, H).length === 1);
  check('small face → crop, large face → whole frame', !!faceRoi(fr.landmarks, W, H) && !faceRoi(synthesizeFrame(anatomicalPose(), { width: W, height: H, camDistance: 0.6, center: [0.5, 1.1] }).landmarks, W, H));
}
{ // light field and hints
  const r = solve(anatomicalPose()); const f = fieldOf(r.res, W, H);
  check('side markers: subject facing the camera has R on the picture\'s left', f.left === 'R' && f.right === 'L');
  check('field encloses the pinned joints', r.res.landmarks2D.pixels.slice(11, 29).every(([x, y]) => x >= f.x0 && x <= f.x1 && y >= f.y0 && y <= f.y1));
  check('label names what is recognised', /^全身/.test(describe(r.res)), describe(r.res));
  check('no hint while everything is fine', coach(r.res, { part: 'body' }) === '');
  const near = solve(anatomicalPose(), { camDistance: 1.6, center: [0.5, 0.75] }); check('全身 with the feet cut off → hint', coach(near.res, { part: 'body' }).includes('足先'), coach(near.res, { part: 'body' }));
  check('nothing in view → hint after 1.5 s, not before', coach({ detected: false }, { lostMs: 500 }) === '' && coach({ detected: false }, { lostMs: 3000 }) !== '');
}
console.log(fails ? `\n${fails} FAILED` : '\nALL PASS'); process.exit(fails ? 1 : 0);
