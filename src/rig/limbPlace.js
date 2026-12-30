// =====================================================================
//  limbPlace.js — an arm or a leg on its own (the rest of the person is not in the picture)
//
//  Without a trunk there is no kinematic chain to pose. Each bone is put directly on its two joint
//  points (camera frame, metres); the rotation about its long axis comes from what is visible:
//    leg   foot direction and knee bend → which way the shin faces
//    arm   elbow bend and the hand → humerus, ulna; pronation = hand against ulna (radius turns)
//  Frames follow conventions.js: X = subject's left, Y = proximal, Z = anterior.
// =====================================================================
import * as THREE from 'three';
import { handFrameFromHandLandmarks } from '../tracking/angles.js';
import { eulerYXZ, mul as mul3, transpose, wrapDeg, clamp } from '../tracking/math3.js';

const V = (a) => new THREE.Vector3(a[0], a[1], a[2]);
const FINGERS = ['thumbMeta', 'thumbProx', 'thumbDist', ...['index', 'middle', 'ring', 'little'].flatMap((f) => [`${f}Prox`, `${f}Mid`, `${f}Dist`])];
const D2R = Math.PI / 180;

/** right-handed frame from a proximal axis y and an approximate x */
function frameYX(y, x) {
  const Y = y.clone().normalize(); let X = x.clone().addScaledVector(Y, -x.dot(Y));
  if (X.lengthSq() < 1e-8) X = new THREE.Vector3(0, 0, 1).addScaledVector(Y, -Y.z).cross(Y).negate();
  X.normalize(); return [X, Y, new THREE.Vector3().crossVectors(X, Y)];
}
const cols = ([x, y, z]) => new THREE.Matrix3().set(x.x, y.x, z.x, x.y, y.y, z.y, x.z, y.z, z.z);
/** the frame's x when the front of the limb faces the camera */
const facing = (y) => new THREE.Vector3().crossVectors(y, new THREE.Vector3(0, 0, 1));

export function createLimbPlacer({ rig, anchor }) {
  const R = rig.rigData, J = R.joints; const jc = (n, x) => V(J[`${n}_${x}`].center);

  /** affine map (A, b) taking the rest bone a→b with side axis x to A→B with side axis X */
  function map(a, b, x, Ta, Tb, X, kw) {
    const kl = Ta.distanceTo(Tb) / a.distanceTo(b); const Fr = cols(frameYX(a.clone().sub(b), x)), Ft = cols(frameYX(Ta.clone().sub(Tb), X));
    const w = kw ?? clamp(kl, 0.85, 1.2);
    const A = Ft.clone().multiply(new THREE.Matrix3().set(w, 0, 0, 0, kl, 0, 0, 0, w)).multiply(Fr.clone().transpose());
    return { A, b: Ta.clone().sub(a.clone().applyMatrix3(A)) };
  }
  const put = (ids, m) => ids.forEach((id) => anchor.place(id, m.A, m.b));
  const at = (m, v) => v.clone().applyMatrix3(m.A).add(m.b);

  /**
   * @param side 'left' | 'right' (the limb's own side)
   * @param p {hip?, knee?, ankle?, heel?, toe?} THREE.Vector3, camera frame
   * @returns ids of the segments that were placed
   */
  function leg(side, p) {
    const x = side === 'left' ? 'L' : 'R'; const shown = []; const X = new THREE.Vector3();
    const thigh = p.hip && p.knee ? p.hip.clone().sub(p.knee).normalize() : null, shank = p.knee && p.ankle ? p.knee.clone().sub(p.ankle).normalize() : null;
    const foot = p.heel && p.toe ? p.toe.clone().sub(p.heel).normalize() : null;
    if (thigh && shank) X.addScaledVector(new THREE.Vector3().crossVectors(thigh, shank), foot ? 0.6 : 1.5); // knee bends backwards only
    if (foot && shank) X.addScaledVector(new THREE.Vector3().crossVectors(shank, foot), 1);                    // toes point forwards
    const main = shank || thigh; if (main && X.lengthSq() < 0.04) X.add(facing(main).multiplyScalar(0.5));
    const rx = V(J[`knee_${x}`].axes.flexion); const hip = jc('hip', x), knee = jc('knee', x), ankle = jc('talocrural', x);
    let mt = null, ms = null, mf = null, ankleT = p.ankle;
    if (foot) {
      const heel = V(R.landmarks[`heel_${x}`]), toe = V(R.landmarks[`toeTip_${x}`]); const up = shank || (p.ankle ? p.ankle.clone().sub(p.heel.clone().lerp(p.toe, 0.25)) : new THREE.Vector3(0, 0, 1));
      const fr = (z, y) => { const Z = z.clone().normalize(), Y = y.clone().addScaledVector(Z, -y.dot(Z)); if (Y.lengthSq() < 1e-6) Y.set(0, 0, 1).addScaledVector(Z, -Z.z); Y.normalize(); return cols([new THREE.Vector3().crossVectors(Y, Z), Y, Z]); };
      const k = p.heel.distanceTo(p.toe) / heel.distanceTo(toe); const A = fr(foot, up).multiplyScalar(k).multiply(fr(toe.clone().sub(heel), new THREE.Vector3(0, 1, 0)).transpose());
      const off = (r, t) => t.clone().sub(r.clone().applyMatrix3(A)); const b = off(heel, p.heel).add(off(toe, p.toe)).multiplyScalar(0.5); if (p.ankle) b.lerp(off(ankle, p.ankle), 0.45);
      mf = { A, b }; ankleT = at(mf, ankle);
    }
    // from the trunk outwards: moving a segment takes its children along
    if (thigh) { mt = map(hip, knee, rx, p.hip, p.knee, X); put([`femur_${x}`], mt); shown.push(`femur_${x}`); }
    if (shank) { ms = map(knee, ankle, rx, p.knee, ankleT, X); put([`tibia_${x}`], ms); shown.push(`tibia_${x}`); }
    if (mf) { put([`talus_${x}`, `foot_${x}`], mf); shown.push(`talus_${x}`, `foot_${x}`); }
    if (mt || ms) { // kneecap: half-way between thigh and shin, in front of the joint
      const q = (m) => new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().setFromMatrix3(m.A)); const rot = (m) => { const e = m.A.elements; const c = [0, 1, 2].map((i) => new THREE.Vector3(e[3 * i], e[3 * i + 1], e[3 * i + 2]).normalize()); return { A: cols(c) }; };
      const Q = mt && ms ? q(rot(mt)).slerp(q(rot(ms)), 0.5) : q(rot(mt || ms)); const A = new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(Q));
      const T = p.knee; put([`patella_${x}`], { A, b: T.clone().sub(knee.clone().applyMatrix3(A)) }); shown.push(`patella_${x}`);
    }
    return shown;
  }

  /**
   * @param p {shoulder?, elbow?, wrist?, hand?} camera frame
   * @param handPts 21 × [x,y,z] hand landmarks (camera frame, already at the wrist's depth) or null
   */
  function arm(side, p, handPts = null) {
    const x = side === 'left' ? 'L' : 'R', s = side === 'left' ? 1 : -1; const shown = [];
    const upper = p.shoulder && p.elbow ? p.shoulder.clone().sub(p.elbow).normalize() : null, fore = p.elbow && p.wrist ? p.elbow.clone().sub(p.wrist).normalize() : null;
    const Hd = handPts ? handFrameFromHandLandmarks(handPts, side) : null; // row-major, columns = hand X, Y, Z
    const X = new THREE.Vector3(); let sure = 0;
    if (upper && fore) { const c = new THREE.Vector3().crossVectors(upper, fore); sure = c.length(); X.addScaledVector(c, -1.4); } // elbow bends forwards only
    if (Hd && sure < 0.5) { // (nearly) straight elbow: from the hand, assuming a forearm half-way to supination
      const a = -s * (-30 + 90) * D2R, hx = new THREE.Vector3(Hd[0], Hd[3], Hd[6]), hz = new THREE.Vector3(Hd[2], Hd[5], Hd[8]);
      X.addScaledVector(hx.multiplyScalar(Math.cos(a)).addScaledVector(hz, Math.sin(a)), 0.5 - sure);
    } else if (!Hd && sure < 0.25) X.add(facing(fore || upper || new THREE.Vector3(0, 1, 0)).multiplyScalar(0.4));
    const rx = V(J[`humeroulnar_${x}`].axes.flexion).negate(); const gh = jc('glenohumeral', x), hu = jc('humeroulnar', x), rc = jc('radiocarpal', x), ru = jc('radioulnar', x);
    if (upper) { put([`humerus_${x}`], map(gh, hu, rx, p.shoulder, p.elbow, X)); shown.push(`humerus_${x}`); }
    let mr = null;
    if (fore) {
      let pron = -30; const [Xu, Yu, Zu] = frameYX(fore, X);
      if (Hd) { const U = [Xu.x, Yu.x, Zu.x, Xu.y, Yu.y, Zu.y, Xu.z, Yu.z, Zu.z]; const [ay] = eulerYXZ(mul3(transpose(U), Hd)); pron = clamp(wrapDeg(-s * ay - 90), -90, 90); }
      const d = pron - (rig.restPose[side].forearm.pronation ?? -84);
      const Q = new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().makeRotationAxis(V(J[`radioulnar_${x}`].axes.pronation).normalize(), d * D2R));
      const turned = (v) => v.clone().sub(ru).applyMatrix3(Q).add(ru); // rest radius turned about the radio-ulnar axis
      const mu = map(hu, turned(rc), rx, p.elbow, p.wrist, X); mr = { A: mu.A.clone().multiply(Q), b: at(mu, ru.clone().sub(ru.clone().applyMatrix3(Q))) };
      put([`ulna_${x}`], mu); put([`radius_${x}`], mr); shown.push(`ulna_${x}`, `radius_${x}`);
    }
    const hand = ['carpalsProximal', 'hand', ...FINGERS].map((b) => `${b}_${x}`);
    if (handPts) { anchor.hand(side, handPts, false); shown.push(...hand); }
    else if (p.wrist && p.hand) { // no finger landmarks: the hand as one piece along wrist → knuckles
      const y = mr ? new THREE.Vector3(1, 0, 0).applyMatrix3(mr.A).normalize() : X.lengthSq() > 0.01 ? X : facing(p.wrist.clone().sub(p.hand).normalize());
      const k = clamp(p.wrist.distanceTo(p.hand) / rc.distanceTo(jc('mcp3', x)), 0.8, 1.25);
      put(hand, map(rc, jc('mcp3', x), new THREE.Vector3(1, 0, 0), p.wrist, p.hand, y, k)); shown.push(...hand);
    }
    return shown;
  }
  return { arm, leg };
}
