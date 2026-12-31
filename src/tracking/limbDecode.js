// =====================================================================
//  limbDecode.js — output maps of the part model (models/limbnet*.onnx) → joints, limbs, evidence
//
//  The model was trained on pictures that show only a part of a person (an arm, a leg, a foot …) and
//  answers per place in the picture: "a knee is here", "this is a forearm", "it points this way".
//  Unlike the body tracker it does not complete the rest of the person, so what it does not report
//  is not in the picture.
//
//  Pure functions (run in the worker and in node tests). Coordinates: map cells, origin top-left.
// =====================================================================
export const KP = ['head', 'shoulder', 'elbow', 'wrist', 'hand', 'hip', 'knee', 'ankle', 'heel', 'toe'];
export const BONES = ['ua', 'fa', 'hd', 'th', 'sh', 'ft', 'tr']; // upper arm, forearm, hand, thigh, shank, foot, trunk
export const ENDS = { ua: ['shoulder', 'elbow'], fa: ['elbow', 'wrist'], hd: ['wrist', 'hand'], th: ['hip', 'knee'], sh: ['knee', 'ankle'], ft: ['heel', 'toe'] };
/** metres, average adult: joint centre → joint centre (hand: wrist → middle knuckle, foot: heel → toe tip) */
export const LENGTH = { ua: 0.275, fa: 0.255, hd: 0.085, th: 0.395, sh: 0.374, ft: 0.23 };
const CHAINS = { arm: ['ua', 'fa', 'hd'], leg: ['th', 'sh', 'ft'] };
export const CHANNELS = 24;
const sig = (x) => 1 / (1 + Math.exp(-x));

/** raw logits (24 × h × w) → {h, w, at(c, i), …} with activations applied */
export function activate(raw, h, w) {
  const n = h * w, out = new Float32Array(raw.length);
  for (let c = 0; c < CHANNELS; c++) for (let i = 0; i < n; i++) { const v = raw[c * n + i]; out[c * n + i] = c >= 17 && c < 23 ? Math.tanh(v) : sig(v); }
  return { h, w, data: out };
}
const kpOf = (m, k) => m.data.subarray(k * m.h * m.w, (k + 1) * m.h * m.w);
const boneOf = (m, b) => m.data.subarray((10 + b) * m.h * m.w, (11 + b) * m.h * m.w);
const zOf = (m, b) => m.data.subarray((17 + b) * m.h * m.w, (18 + b) * m.h * m.w);

/** local maxima of a joint map, refined to a fraction of a cell */
export function peaks(map, h, w, { th = 0.22, max = 6, dist = 2.5 } = {}) {
  const c = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = map[y * w + x]; if (v < th) continue; let top = true;
    for (let j = -1; j <= 1 && top; j++) for (let i = -1; i <= 1; i++) { const X = x + i, Y = y + j; if ((i || j) && X >= 0 && Y >= 0 && X < w && Y < h && map[Y * w + X] > v) { top = false; break; } }
    if (!top) continue;
    let sx = 0, sy = 0, s = 0; // centroid of the 5 × 5 neighbourhood
    for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) { const X = x + i, Y = y + j; if (X < 0 || Y < 0 || X >= w || Y >= h) continue; const q = map[Y * w + X] ** 2; sx += q * (X + 0.5); sy += q * (Y + 0.5); s += q; }
    c.push({ x: sx / s, y: sy / s, s: v });
  }
  c.sort((a, b) => b.s - a.s); const out = [];
  for (const p of c) { if (out.length >= max) break; if (!out.some((q) => Math.hypot(q.x - p.x, q.y - p.y) < dist)) out.push(p); }
  return out;
}

const sample = (map, h, w, x, y) => { const X = Math.min(w - 1, Math.max(0, Math.floor(x))), Y = Math.min(h - 1, Math.max(0, Math.floor(y))); return map[Y * w + X]; };
/** highest value of a map near a point */
function around(map, h, w, p, r = 3) { let b = 0; for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) { const X = Math.floor(p.x) + i, Y = Math.floor(p.y) + j; if (X >= 0 && Y >= 0 && X < w && Y < h && map[Y * w + X] > b) b = map[Y * w + X]; } return b; }
/** mean of a map along a segment */
function along(map, h, w, a, b, n = 9) { let s = 0; for (let i = 0; i <= n; i++) { const t = 0.08 + 0.84 * i / n; s += sample(map, h, w, a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t); } return s / (n + 1); }

/**
 * Where a bone goes when only one of its ends is in the picture: follow the bone map away from the
 * joint `a` to where it stops, but not back along the neighbouring bone (which ends in `other`): knees and
 * elbows hardly ever close to less than 50° in a picture where one of the bones is cut off. @returns {x, y, cut: ends at the picture border} or null
 */
function follow(map, h, w, a, other = null) {
  let best = null; const ol = other ? Math.hypot(other.x - a.x, other.y - a.y) : 0;
  for (let k = 0; k < 72; k++) {
    const dx = Math.cos(k * Math.PI / 36), dy = Math.sin(k * Math.PI / 36); if (ol > 1.5 && ((other.x - a.x) * dx + (other.y - a.y) * dy) / ol > 0.64) continue; let s = 0, r = 1, last = 0, miss = 0, cut = false;
    for (; r < Math.max(h, w) * 1.5; r += 0.75) { const x = a.x + dx * r, y = a.y + dy * r; if (x < 0 || y < 0 || x >= w || y >= h) { cut = miss === 0; break; } const v = sample(map, h, w, x, y); if (v > 0.4) { s += v; last = r; miss = 0; } else if (++miss > 3) break; }
    // side balance: the axis of the bone, not a diagonal through it
    let side = 0; for (let q = 1; q <= last; q += 1.5) for (const o of [1, 2, 3]) side += Math.abs(sample(map, h, w, a.x + dx * q - dy * o, a.y + dy * q + dx * o) - sample(map, h, w, a.x + dx * q + dy * o, a.y + dy * q - dx * o));
    const score = s - 0.25 * side; if (last > 2.5 && (!best || score > best.score)) best = { score, x: a.x + dx * last, y: a.y + dy * last, cut, len: last };
  }
  return best;
}

/** mean z-direction (+ = distal end nearer to the camera) and left-ness of a bone */
function boneInfo(m, b, a, c) {
  const { h, w } = m, bm = boneOf(m, b), z = zOf(m, b), sd = m.data.subarray(23 * h * w, 24 * h * w); let s = 1e-6, sz = 0, sl = 0;
  for (let i = 0; i <= 12; i++) { const x = a.x + (c.x - a.x) * i / 12, y = a.y + (c.y - a.y) * i / 12; if (x < 0 || y < 0 || x >= w || y >= h) continue; const q = sample(bm, h, w, x, y); s += q; sz += q * sample(z, h, w, x, y); sl += q * sample(sd, h, w, x, y); }
  return { z: sz / s, left: sl / s, w: s };
}

/**
 * @returns {limbs: [{type:'arm'|'leg', pts:{joint:{x,y,s,inferred?}}, z:{bone}, left:0..1, score, bones:[…]}],
 *           evidence: {joint: best score, bone: covered share of the picture}}
 */
export function decode(raw, h, w, { th = 0.1 } = {}) {
  const m = activate(raw, h, w); const P = {}; KP.forEach((k, i) => { P[k] = peaks(kpOf(m, i), h, w, { th }); });
  const evidence = {}; KP.forEach((k, i) => { let b = 0; for (const v of kpOf(m, i)) if (v > b) b = v; evidence[k] = b; });
  BONES.forEach((b, i) => { let n = 0; for (const v of boneOf(m, i)) if (v > 0.5) n++; evidence[b] = n / (h * w); });

  // ---- pairs of joints joined by a bone ----
  const pairs = {};
  for (const b of ['ua', 'fa', 'hd', 'th', 'sh', 'ft']) {
    const [A, C] = ENDS[b], bm = boneOf(m, BONES.indexOf(b)); const list = [];
    P[A].forEach((a, i) => P[C].forEach((c, j) => { const l = Math.hypot(a.x - c.x, a.y - c.y); if (l < 0.6) return; const q = along(bm, h, w, a, c); if (q > (b === 'th' || b === 'ua' ? 0.62 : b === 'ft' ? 0.55 : 0.4)) list.push({ i, j, q: q * Math.pow(a.s * c.s, 0.25), l }); })); // the bone maps are the more reliable witnesses, joints are often hidden
    list.sort((x, y) => y.q - x.q); const ui = new Set(), uj = new Set(); pairs[b] = [];
    for (const p of list) { if (ui.has(p.i) || uj.has(p.j)) continue; ui.add(p.i); uj.add(p.j); pairs[b].push(p); }
  }

  // ---- chains ----
  const limbs = [];
  for (const [type, [prox, mid, dist]] of Object.entries(CHAINS)) {
    const [jA, jB] = ENDS[prox], jC = ENDS[mid][1]; const taken = { [jA]: new Set(), [jB]: new Set(), [jC]: new Set(), wrist: new Set(), hand: new Set(), heel: new Set(), toe: new Set() };
    const mk = () => ({ type, pts: {}, q: 0, n: 0 }); const put = (L, k, i) => { L.pts[k] = { ...P[k][i] }; taken[k].add(i); };
    const make = (L) => { limbs.push(L); return L; };
    for (const p of pairs[mid]) { const L = make(mk()); put(L, jB, p.i); put(L, jC, p.j); L.q += p.q; L.n++; const u = pairs[prox].find((q) => q.j === p.i); if (u) { put(L, jA, u.i); L.q += u.q; L.n++; } }
    for (const u of pairs[prox]) if (!taken[jB].has(u.j) && !taken[jA].has(u.i)) { const L = make(mk()); put(L, jA, u.i); put(L, jB, u.j); L.q += u.q; L.n++; }
    // distal part: hand on the wrist; foot (heel–toe) on the nearest ankle
    for (const d of pairs[dist]) {
      const e = P[ENDS[dist][0]][d.i], t = P[ENDS[dist][1]][d.j]; let L;
      if (type === 'arm') L = limbs.find((q) => q.type === 'arm' && q.pts.wrist && Math.hypot(q.pts.wrist.x - e.x, q.pts.wrist.y - e.y) < 0.01);
      else {
        let bd = Infinity; const seg = (a) => { const vx = t.x - e.x, vy = t.y - e.y, u = Math.min(1, Math.max(0, ((a.x - e.x) * vx + (a.y - e.y) * vy) / (vx * vx + vy * vy + 1e-6))); return Math.hypot(a.x - e.x - u * vx, a.y - e.y - u * vy); };
        for (const q of limbs) if (q.type === 'leg' && q.pts.ankle && !q.pts.toe) { const dd = seg(q.pts.ankle); if (dd < bd && dd < Math.max(3, 0.6 * d.l)) { bd = dd; L = q; } }
        if (!L) { let i = -1; bd = Infinity; P.ankle.forEach((a, k) => { if (taken.ankle.has(k)) return; const dd = seg(a); if (dd < bd && dd < Math.max(3, 0.6 * d.l)) { bd = dd; i = k; } }); L = make(mk()); if (i >= 0) put(L, 'ankle', i); }
      }
      L ||= make(mk()); put(L, ENDS[dist][0], d.i); put(L, ENDS[dist][1], d.j); L.q += d.q; L.n++;
    }
    // single strong middle joints (elbow, wrist, knee, ankle) with a bone leading away from them
    for (const k of [jB, jC]) P[k].forEach((p, i) => { if (p.s > 0.3 && !taken[k].has(i) && Math.max(around(boneOf(m, BONES.indexOf(prox)), h, w, p), around(boneOf(m, BONES.indexOf(mid)), h, w, p)) > 0.6 && !limbs.some((L) => L.type === type && Object.values(L.pts).some((q) => Math.hypot(q.x - p.x, q.y - p.y) < 3))) { const L = make(mk()); put(L, k, i); L.q += 0.75 * Math.sqrt(p.s); L.n++; } });
  }

  // ---- bones of one limb have to fit together in size ----
  for (const L of limbs) {
    const k = {}; for (const b of CHAINS[L.type]) { const a = L.pts[ENDS[b][0]], c = L.pts[ENDS[b][1]]; if (a && c && b !== 'hd') k[b] = Math.hypot(a.x - c.x, a.y - c.y) / LENGTH[b]; }
    const top = Math.max(0, ...Object.values(k)); const [prox, mid, dist] = CHAINS[L.type];
    if (k[prox] < 0.33 * top) { delete L.pts[ENDS[prox][0]]; delete k[prox]; } // a stub of a thigh / upper arm: rather continue it from the bone map
    if (k[mid] < 0.33 * top && k[dist] === top) delete L.pts[ENDS[mid][0]];
  }

  // ---- bones that leave the picture ----
  for (const L of limbs) {
    const [prox, mid] = CHAINS[L.type]; const ext = (b, from, to, next) => { if (!L.pts[from] || L.pts[to]) return; const e = follow(boneOf(m, BONES.indexOf(b)), h, w, L.pts[from], L.pts[next]); if (e) L.pts[to] = { x: e.x, y: e.y, s: 0.3, inferred: true, cut: e.cut }; };
    ext(mid, ENDS[mid][0], ENDS[mid][1], ENDS[prox][0]); ext(mid, ENDS[mid][1], ENDS[mid][0]); ext(prox, ENDS[prox][1], ENDS[prox][0], ENDS[mid][1]); if (!L.pts[ENDS[prox][1]]?.inferred) ext(prox, ENDS[prox][0], ENDS[prox][1]);
    let l = 0, wl = 1e-6; L.z = {}; L.bones = [];
    for (const b of CHAINS[L.type]) { const [A, C] = ENDS[b]; if (!L.pts[A] || !L.pts[C]) continue; const i = boneInfo(m, BONES.indexOf(b), L.pts[A], L.pts[C]); L.z[b] = i.z; L.bones.push(b); l += i.left * i.w; wl += i.w; }
    L.left = L.bones.length ? l / wl : 0.5; L.score = L.q / Math.max(1, L.n); const xs = Object.values(L.pts); L.extent = Math.max(Math.max(...xs.map((p) => p.x)) - Math.min(...xs.map((p) => p.x)), Math.max(...xs.map((p) => p.y)) - Math.min(...xs.map((p) => p.y)));
  }
  limbs.sort((a, b) => b.score * Math.sqrt(b.extent + 1) - a.score * Math.sqrt(a.extent + 1));
  return { limbs: distinct(limbs), evidence, peaks: P };
}

/** drop second readings of the same limb (weak extra joint peaks on a bone that is already explained) */
function distinct(limbs) {
  const out = []; const seg = (p, a, b) => { const vx = b.x - a.x, vy = b.y - a.y, u = Math.min(1, Math.max(0, ((p.x - a.x) * vx + (p.y - a.y) * vy) / (vx * vx + vy * vy + 1e-6))); return Math.hypot(p.x - a.x - u * vx, p.y - a.y - u * vy); };
  const sc = (L) => Math.max(...L.bones.map((b) => Math.hypot(L.pts[ENDS[b][0]].x - L.pts[ENDS[b][1]].x, L.pts[ENDS[b][0]].y - L.pts[ENDS[b][1]].y) / LENGTH[b]), 0); // cells per metre
  const same = (A, B) => {
    const k = sc(A); // two feet / hands cannot be in one place
    for (const j of ['heel', 'toe', 'hand']) { const p = B.pts[j], q = A.pts[j]; if (p && q && Math.hypot(p.x - q.x, p.y - q.y) < 0.05 * k) return true; }
    // one leg has one foot: a second heel–toe reading at an ankle that already has its foot
    const an = A.pts.ankle, foot = B.pts.heel && B.pts.toe && !['ankle', 'knee', 'hip'].some((j) => B.pts[j] && !B.pts[j].inferred);
    if (an && foot && (Math.hypot(an.x - B.pts.heel.x, an.y - B.pts.heel.y) < 0.12 * k || seg(an, B.pts.heel, B.pts.toe) < 0.06 * k)) return true;
    let d = 0, n = 0; for (const b of B.bones) { const p = B.pts[ENDS[b][0]], q = B.pts[ENDS[b][1]]; for (let i = 1; i < 6; i++) { const m = { x: p.x + (q.x - p.x) * i / 6, y: p.y + (q.y - p.y) * i / 6 }; d += Math.min(...A.bones.map((c) => seg(m, A.pts[ENDS[c][0]], A.pts[ENDS[c][1]])), 1e3); n++; } }
    if (n && A.bones.length && d / n < 0.055 * k) return true; // runs along the same limb
    // is every bone of B on the same bone of A?
    const bs = B.bones.filter((b) => !B.pts[ENDS[b][0]].inferred && !B.pts[ENDS[b][1]].inferred);
    if (!bs.length) return Object.entries(B.pts).filter(([, p]) => !p.inferred).every(([k, p]) => A.pts[k] && Math.hypot(A.pts[k].x - p.x, A.pts[k].y - p.y) < Math.max(4, 0.2 * A.extent));
    return bs.every((b) => { const [i, j] = ENDS[b], p = B.pts[i], q = B.pts[j], a = A.pts[i], c = A.pts[j]; if (!a || !c) return false; const l = Math.max(Math.hypot(p.x - q.x, p.y - q.y), Math.hypot(a.x - c.x, a.y - c.y)); return seg({ x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 }, a, c) < 0.28 * l; });
  };
  for (const L of limbs) if (!out.some((A) => A.type === L.type && same(A, L))) out.push(L);
  return out;
}
