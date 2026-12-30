// =====================================================================
//  imageAnchor.js — pin the posed skeleton to the joints seen in the picture
//
//  rig.setPose() places the bones by forward kinematics: joint angles → pelvis → … → wrist.
//  Small angle / length errors add up along the chain, so on real footage the wrist and ankle
//  ended up 5–12 cm away from where they are in the video. Here the FK result is only the
//  starting point (it supplies depth, axial rotation and the coupled motions); every joint that
//  the camera sees is then moved onto its own image ray:
//
//    trunk      pelvis on the hips, lumbar spine bent / stretched so the shoulders fit
//    girdle     clavicle + scapula shifted so the humeral head is on the shoulder point
//    limbs      humerus → elbow, forearm → wrist, femur → knee, tibia → ankle (swing about the
//               proximal joint + a small axial stretch; the forearm keeps its pronation)
//    foot       turned so heel → toe agrees with the picture
//    neck/head  skull on the face fit, cervical spine bridging it to the thorax
//    hands      every hand bone on its own landmarks
//
//  All matrices here are ROOT-LOCAL (metres, axes = camera axes: +X image right, +Y up,
//  +Z toward the camera). The camera sits at −T.
// =====================================================================
import * as THREE from 'three';

const SFX = { left: 'L', right: 'R' };
const LUMBAR = ['L5', 'L4', 'L3', 'L2', 'L1'];
const CERVICAL = ['C7', 'C6', 'C5', 'C4', 'C3', 'C2', 'C1'];
const V3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

export function createImageAnchor(rig) {
  const { segments: segs, order, rigData: R } = rig;
  const J = R.joints;
  const RL = {}; for (const s of order) RL[s.id] = new THREE.Matrix4();
  const inv = new THREE.Matrix4();

  const pos = (id) => new THREE.Vector3().setFromMatrixPosition(RL[id]);
  function refresh(seg) { // recompute root-local matrices below (and including) seg from the group locals
    if (seg.group.matrixAutoUpdate) seg.group.updateMatrix();
    if (seg.parent) RL[seg.id].multiplyMatrices(RL[seg.parent], seg.group.matrix); else RL[seg.id].copy(seg.group.matrix);
    for (const c of seg.children) refresh(c);
  }
  /** give a segment a new root-local matrix; children follow rigidly unless they are set afterwards */
  function set(id, M, follow = true) {
    const seg = segs[id]; if (!seg) return;
    RL[id].copy(M);
    seg.group.matrixAutoUpdate = false;
    if (seg.parent) seg.group.matrix.multiplyMatrices(inv.copy(RL[seg.parent]).invert(), M); else seg.group.matrix.copy(M);
    seg.group.matrixWorldNeedsUpdate = true;
    if (follow) for (const c of seg.children) refresh(c);
  }

  /** v ↦ p1 + A (v − p0) with A given as quaternion + axial stretch k along unit axis a (before the rotation) */
  function about(p0, p1, q, a = null, k = 1) {
    const M = new THREE.Matrix4().makeTranslation(p1.x, p1.y, p1.z).multiply(new THREE.Matrix4().makeRotationFromQuaternion(q));
    if (a && Math.abs(k - 1) > 1e-6) {
      const s = k - 1;
      M.multiply(new THREE.Matrix4().set(1 + s * a.x * a.x, s * a.x * a.y, s * a.x * a.z, 0, s * a.y * a.x, 1 + s * a.y * a.y, s * a.y * a.z, 0, s * a.z * a.x, s * a.z * a.y, 1 + s * a.z * a.z, 0, 0, 0, 0, 1));
    }
    return M.multiply(new THREE.Matrix4().makeTranslation(-p0.x, -p0.y, -p0.z));
  }
  const swing = (a, b) => new THREE.Quaternion().setFromUnitVectors(a.clone().normalize(), b.clone().normalize());
  const mul = (A, B) => new THREE.Matrix4().multiplyMatrices(A, B);

  /** call after rig.setPose(): reads the FK result */
  function begin() { refresh(order[0]); }

  // ---------------- image rays ----------------
  /** plan: {T, f, cx, cy, px(i) → [u,v], w(i) → 0..1, wrist?: {left:[u,v]|null, right:…}} */
  function rayer(plan) {
    const { T, f, cx, cy } = plan; const O = new THREE.Vector3(-T.x, -T.y, -T.z);
    return {
      O,
      /** the point of the ray through pixel uv that is as far from the camera as p */
      at(p, uv) { const D = -(p.z + T.z); return new THREE.Vector3((uv[0] - cx) * D / f - T.x, -(uv[1] - cy) * D / f - T.y, p.z); },
      /** slide `t` along its ray until |t − s| is a plausible bone length (kmin…kmax × L) */
      withLength(s, t, L, kmin = 0.88, kmax = 1.15) {
        const d = t.distanceTo(s); const l = clamp(d, kmin * L, kmax * L); if (l === d) return t;
        const r = t.clone().sub(O), o = O.clone().sub(s);
        const a = r.dot(r), b = 2 * o.dot(r), c = o.dot(o) - l * l; const disc = b * b - 4 * a * c;
        let lam = -b / (2 * a);
        if (disc > 0) { const q = Math.sqrt(disc) / (2 * a); lam = Math.abs(lam + q - 1) < Math.abs(lam - q - 1) ? lam + q : lam - q; }
        return O.clone().addScaledVector(r, clamp(lam, 0.7, 1.4));
      },
    };
  }

  // ---------------- spine-like chains ----------------
  /** bend (equal share per level) and stretch the vertebrae `ids` so that the point `end` reaches `goal` */
  function bridge(ids, end, goal, kmin, kmax) {
    const M = ids.map((id) => RL[id].clone()); const p0 = pos(ids[0]); let e = end.clone();
    const v0 = e.clone().sub(p0), v1 = goal.clone().sub(p0); if (v0.length() < 1e-4 || v1.length() < 1e-4) return;
    const k = clamp(v1.length() / v0.length(), kmin, kmax);
    const A = about(p0, p0, new THREE.Quaternion(), v0.clone().normalize(), k);
    for (const m of M) m.premultiply(A); e.applyMatrix4(A);
    for (let it = 0; it < 3; it++) {
      const q = swing(e.clone().sub(p0), v1); if (q.w > 0.999995) break;
      const part = new THREE.Quaternion().slerp(q, 1.0 / ids.length);
      for (let i = 0; i < ids.length; i++) {
        const p = new THREE.Vector3().setFromMatrixPosition(M[i]); const B = about(p, p, part);
        for (let j = i; j < ids.length; j++) M[j].premultiply(B); e.applyMatrix4(B);
      }
    }
    const rest = goal.clone().sub(e); // what bending and stretching could not reach is shared by the discs
    ids.forEach((id, i) => { const t = rest.clone().multiplyScalar((i + 1) / (ids.length + 1)); M[i].premultiply(new THREE.Matrix4().makeTranslation(t.x, t.y, t.z)); set(id, M[i], false); });
  }

  /** hip joints onto the hip points: small roll + width change of the pelvis (thighs and spine are not deformed) */
  function pelvis(plan) {
    const w = Math.min(plan.w(23), plan.w(24)); if (!(w > 0)) return; const ray = rayer(plan);
    const l = pos('femur_L'), r = pos('femur_R'), c = l.clone().add(r).multiplyScalar(0.5);
    const v0 = l.clone().sub(r), v1 = ray.at(l, plan.px(23)).sub(ray.at(r, plan.px(24)));
    const q = swing(v0, v1), ang = 2 * Math.acos(clamp(Math.abs(q.w), 0, 1));
    const part = new THREE.Quaternion().slerp(q, w * Math.min(1, 0.2 / Math.max(ang, 1e-6)));
    const keep = {}; for (const id of ['femur_L', 'femur_R', 'L5']) keep[id] = RL[id].clone();
    set('pelvis', mul(about(c, c, part, v0.clone().normalize(), clamp(1 + (v1.length() / v0.length() - 1) * w, 0.85, 1.2)), RL.pelvis));
    for (const id of ['femur_L', 'femur_R']) set(id, keep[id].setPosition(pos(id)));
    set('L5', keep.L5.setPosition(pos('L5')));
  }

  /** shoulders over hips: the thorax keeps its orientation, pelvis tilt and lumbar spine take up the difference */
  function trunk(plan) {
    const w = Math.min(plan.w(11), plan.w(12), plan.w(23), plan.w(24)); if (!(w > 0)) return;
    const ray = rayer(plan); const m = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    const hip = pos('femur_L').add(pos('femur_R')).multiplyScalar(0.5), sh = pos('humerus_L').add(pos('humerus_R')).multiplyScalar(0.5);
    const d = ray.at(sh, m(plan.px(11), plan.px(12))).sub(sh).multiplyScalar(w).clampLength(0, 0.18);
    if (d.length() < 1e-4) return;
    const th0 = RL.thorax.clone(), goal = pos('thorax').add(d); const fem = { femur_L: RL.femur_L.clone(), femur_R: RL.femur_R.clone() };
    // pelvic tilt is not observable from the hips alone → let it take half of the sagittal part
    const x = new THREE.Vector3().setFromMatrixColumn(RL.pelvis, 0).normalize();
    const a = pos('thorax').sub(hip).projectOnPlane(x), b = goal.clone().sub(hip).projectOnPlane(x);
    const ang = clamp(0.5 * Math.atan2(new THREE.Vector3().crossVectors(a, b).dot(x), a.dot(b)), -0.2, 0.2);
    set('pelvis', mul(about(hip, hip, new THREE.Quaternion().setFromAxisAngle(x, ang)), RL.pelvis));
    bridge(LUMBAR, pos('thorax'), goal, 0.8, 1.3);
    set('thorax', th0.setPosition(goal));
    for (const id of ['femur_L', 'femur_R']) set(id, fem[id].setPosition(pos(id))); // thighs keep their direction
  }

  /** humeral head onto the shoulder point: clavicle swings about the SC joint, scapula glides along */
  function girdle(plan, side, wi) {
    const x = SFX[side]; const w = plan.w(wi); if (!(w > 0)) return; const gh = pos(`humerus_${x}`);
    const d = rayer(plan).at(gh, plan.px(wi)).sub(gh).multiplyScalar(w).clampLength(0, 0.06); if (d.length() < 1e-4) return;
    const sc = pos(`clavicle_${x}`), ac = pos(`scapula_${x}`); const v0 = ac.clone().sub(sc), v1 = v0.clone().add(d);
    const scap = RL[`scapula_${x}`].clone().premultiply(new THREE.Matrix4().makeTranslation(d.x, d.y, d.z));
    set(`clavicle_${x}`, mul(about(sc, sc, swing(v0, v1), v0.clone().normalize(), v1.length() / v0.length()), RL[`clavicle_${x}`]), false);
    set(`scapula_${x}`, scap);
  }

  /** two-bone limb: A (kept) → B → C; `upper` / `lower` are the bones of each part, `rest` what hangs below C */
  function limb(ray, { A, B, C, upper, lower, rest, uvB, wB, uvC, wC }) {
    const a = pos(A), b0 = pos(B), c0 = pos(C);
    const M0 = {}; for (const id of [...upper, ...lower, ...rest]) M0[id] = RL[id].clone();
    let b1 = b0.clone(); if (wB > 0) b1.lerp(ray.withLength(a, ray.at(b0, uvB), b0.distanceTo(a)), wB);
    const u0 = b0.clone().sub(a), u1 = b1.clone().sub(a), q1 = swing(u0, u1);
    const K1 = about(a, a, q1, u0.clone().normalize(), u1.length() / u0.length());
    const C1 = about(b0, b1, q1);                       // rigid carry of everything below B
    const cc = c0.clone().applyMatrix4(C1);
    let c1 = cc.clone(); if (wC > 0) c1.lerp(ray.withLength(b1, ray.at(cc, uvC), c0.distanceTo(b0)), wC);
    const v0 = cc.clone().sub(b1), v1 = c1.clone().sub(b1), q2 = swing(v0, v1);
    const K2 = mul(about(b1, b1, q2, v0.clone().normalize(), v1.length() / v0.length()), C1);
    const C2 = mul(about(cc, c1, q2), C1);
    for (const id of upper) set(id, mul(K1, M0[id]), true);
    for (const id of lower) set(id, mul(K2, M0[id]), false);
    for (const id of rest) set(id, mul(C2, M0[id]), true);
  }

  function arm(plan, side) {
    const x = SFX[side], L = side === 'left' ? [11, 13, 15] : [12, 14, 16]; const hw = plan.wrist?.[side];
    limb(rayer(plan), { A: `humerus_${x}`, B: `ulna_${x}`, C: `carpalsProximal_${x}`, upper: [`humerus_${x}`], lower: [`ulna_${x}`, `radius_${x}`], rest: [`carpalsProximal_${x}`],
      uvB: plan.px(L[1]), wB: plan.w(L[1]), uvC: hw || plan.px(L[2]), wC: hw ? 1 : plan.w(L[2]) });
  }
  const footRest = {}; for (const x of ['L', 'R']) footRest[x] = { heel: V3(R.landmarks[`heel_${x}`]), toe: V3(R.landmarks[`toeTip_${x}`]) };
  function leg(plan, side) {
    const x = SFX[side], L = side === 'left' ? [23, 25, 27, 29, 31] : [24, 26, 28, 30, 32]; const ray = rayer(plan);
    limb(ray, { A: `femur_${x}`, B: `tibia_${x}`, C: `talus_${x}`, upper: [`femur_${x}`], lower: [`tibia_${x}`], rest: [`talus_${x}`],
      uvB: plan.px(L[1]), wB: plan.w(L[1]), uvC: plan.px(L[2]), wC: plan.w(L[2]) });
    const w = Math.min(plan.w(L[2]), plan.w(L[3]), plan.w(L[4])); if (!(w > 0)) return;
    const FM = mul(RL[`foot_${x}`], segs[`foot_${x}`].holder.matrix);
    const h = footRest[x].heel.clone().applyMatrix4(FM), t = footRest[x].toe.clone().applyMatrix4(FM);
    const v0 = t.clone().sub(h), v1 = ray.at(t, plan.px(L[4])).sub(ray.at(h, plan.px(L[3]))); const l = v0.length();
    const xy = Math.hypot(v1.x, v1.y); v1.z = xy < l ? (v0.z < 0 ? -1 : 1) * Math.sqrt(l * l - xy * xy) : 0;
    const q = swing(v0, v1); const ang = 2 * Math.acos(clamp(Math.abs(q.w), 0, 1)); if (ang < 1e-3) return;
    const part = new THREE.Quaternion().slerp(q, w * Math.min(1, 1.2 / ang)); const a = pos(`talus_${x}`);
    set(`talus_${x}`, mul(about(a, a, part), RL[`talus_${x}`]));
  }

  /** trunk, shoulder girdle, arms and legs onto the picture */
  function body(plan, { hips = true } = {}) {
    if (hips) { pelvis(plan); trunk(plan); }
    girdle(plan, 'left', 11); girdle(plan, 'right', 12);
    arm(plan, 'left'); arm(plan, 'right');
    if (hips) { leg(plan, 'left'); leg(plan, 'right'); }
  }

  /**
   * Skull on the face. head: {ao: root-local position of the atlanto-occipital joint, quaternion,
   * scale} (scale: the face fit is only defined up to size × distance, see overlay.js).
   */
  function head({ ao, quaternion, scale = 1 }) {
    const goal = Array.isArray(ao) ? V3(ao) : ao.clone();
    bridge(CERVICAL, pos('skull'), goal, 0.7, 1.5);
    const q = quaternion ? new THREE.Quaternion(...quaternion) : new THREE.Quaternion().setFromRotationMatrix(RL.skull);
    set('skull', new THREE.Matrix4().compose(goal, q, new THREE.Vector3(scale, scale, scale)));
  }

  /** put a segment so that its REST geometry (world metres of rig.json) maps by v ↦ A v + b */
  function place(segId, A, b) { // group frame = S (v − c)
    const seg = segs[segId]; if (!seg) return;
    const e = A.clone().multiply(seg.S.clone().invert()).elements, tr = seg.center.clone().applyMatrix3(A).add(b);
    set(segId, new THREE.Matrix4().set(e[0], e[3], e[6], tr.x, e[1], e[4], e[7], tr.y, e[2], e[5], e[8], tr.z, 0, 0, 0, 1), false);
  }

  /**
   * One hand from its 21 landmarks (root-local): carpals / metacarpals by a similarity fit (wrist,
   * MCP 2 / 3 / 5), each phalanx on its own landmark segment.
   * @param forearm true = radius and ulna follow the hand (the arm itself is not in the picture)
   */
  function hand(side, L, forearm = false) {
    if (!L || L.length < 21) return;
    const x = SFX[side]; const V = (i) => V3(L[i]); const jc = (id) => V3(J[`${id}_${x}`].center);
    const sim = similarity([jc('radiocarpal'), jc('mcp2'), jc('mcp3'), jc('mcp5')], [V(0), V(5), V(9), V(17)]); if (!sim) return;
    const lin = (q, s) => new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(q)).multiplyScalar(s);
    const A0 = lin(sim.q, sim.s);
    for (const id of [...(forearm ? ['ulna', 'radius'] : []), 'carpalsProximal', 'hand']) place(`${id}_${x}`, A0, sim.t);
    const tip = (n) => V3(R.landmarks[`${n}Tip_${x}`]);
    const bones = [['thumbMeta', jc('cmc1'), jc('mcp1'), 1, 2], ['thumbProx', jc('mcp1'), jc('ip1'), 2, 3], ['thumbDist', jc('ip1'), tip('thumb'), 3, 4]];
    for (const [f, n, i] of [['index', 2, 5], ['middle', 3, 9], ['ring', 4, 13], ['little', 5, 17]]) {
      bones.push([`${f}Prox`, jc(`mcp${n}`), jc(`pip${n}`), i, i + 1], [`${f}Mid`, jc(`pip${n}`), jc(`dip${n}`), i + 1, i + 2], [`${f}Dist`, jc(`dip${n}`), tip(f), i + 2, i + 3]);
    }
    for (const [name, c, e, ia, ib] of bones) {
      const dr = e.clone().sub(c), dt = V(ib).sub(V(ia)); if (dr.length() < 1e-6 || dt.length() < 1e-6) continue;
      const k = dt.length() / dr.length(); dr.applyQuaternion(sim.q);
      const A = lin(swing(dr, dt).multiply(sim.q), k);
      place(`${name}_${x}`, A, V(ia).sub(c.clone().applyMatrix3(A)));
    }
  }

  return { begin, body, head, hand, place, position: pos, matrices: RL };
}

/** least-squares similarity (Umeyama; rotation by Horn's quaternion method): target ≈ s·R·rest + t */
export function similarity(P, Q) {
  const n = P.length; const cp = new THREE.Vector3(), cq = new THREE.Vector3();
  P.forEach((p) => cp.add(p)); Q.forEach((q) => cq.add(q)); cp.multiplyScalar(1 / n); cq.multiplyScalar(1 / n);
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; let vp = 0;
  for (let i = 0; i < n; i++) {
    const a = P[i].clone().sub(cp).toArray(), b = Q[i].clone().sub(cq).toArray(); vp += a[0] ** 2 + a[1] ** 2 + a[2] ** 2;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r][c] += a[r] * b[c];
  }
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
  const N = [[xx + yy + zz, yz - zy, zx - xz, xy - yx], [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy], [xy - yx, zx + xz, yz + zy, -xx - yy + zz]];
  const shift = Math.abs(N[0][0]) + Math.abs(N[1][1]) + Math.abs(N[2][2]) + Math.abs(N[3][3]) + 1e-9;
  let v = [1, 0, 0, 0];
  for (let it = 0; it < 80; it++) {
    const w = N.map((row, r) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2] + row[3] * v[3] + shift * v[r]);
    const l = Math.hypot(...w); if (!(l > 0)) return null; const nv = w.map((c) => c / l);
    const d = Math.abs(nv[0] - v[0]) + Math.abs(nv[1] - v[1]) + Math.abs(nv[2] - v[2]) + Math.abs(nv[3] - v[3]); v = nv; if (d < 1e-7) break;
  }
  const q = new THREE.Quaternion(v[1], v[2], v[3], v[0]).normalize(); let num = 0;
  for (let i = 0; i < n; i++) num += Q[i].clone().sub(cq).dot(P[i].clone().sub(cp).applyQuaternion(q));
  const s = num / vp; if (!(s > 0)) return null;
  return { s, q, t: cq.clone().sub(cp.clone().applyQuaternion(q).multiplyScalar(s)) };
}
