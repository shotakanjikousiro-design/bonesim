// =====================================================================
//  limbTrack.js — limbs found by the part model, followed over time and lifted to 3-D
//
//  The model gives joints in the picture and, per bone, how much it points toward the camera
//  (z = −1 … 1). With average bone lengths that fixes the distance and the depth of every joint.
//  Joints are smoothed (One Euro, in body units).
//
//  Left / right: one limb on its own often does not show it. `left` (0..1) collects votes — the
//  body seen a moment ago, the hand model, the body model when both legs are in view — and `sure`
//  says whether they are enough. The user can always set the side (tap on the R / L marker).
// =====================================================================
import { ENDS, LENGTH } from './limbDecode.js';
import { OneEuroVector } from './filters.js';

const CHAIN = { arm: ['ua', 'fa', 'hd'], leg: ['th', 'sh', 'ft'] };
const ORDER = { arm: ['shoulder', 'elbow', 'wrist', 'hand'], leg: ['hip', 'knee', 'ankle', 'heel', 'toe'] };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

/** picture scale of one limb in px per metre (weighted by how much of each bone is really seen) */
export function limbScale(L) {
  let s = 0, w = 0, floor = 0;
  for (const b of CHAIN[L.type]) {
    const [A, C] = ENDS[b], a = L.pts[A], c = L.pts[C]; if (!a || !c) continue;
    const l = dist(a, c), flat = Math.sqrt(1 - clamp(L.z[b] ?? 0, -0.92, 0.92) ** 2);
    if (a.inferred || c.inferred) { if (a.cut || c.cut) floor = Math.max(floor, l / LENGTH[b]); continue; } // a cut bone is at least this long
    const q = (b === 'hd' ? 0.4 : 1) * Math.min(a.s, c.s) * l * flat; s += q * Math.log(l / (LENGTH[b] * flat)); w += q;
  }
  const v = w > 0 ? Math.exp(s / w) : 0; return Math.max(v, floor);
}

export function createLimbTracker({ keepMs = 350, rememberMs = 20000 } = {}) {
  let tracks = [], nextId = 1; const override = new Map(); // track id → side chosen by the user
  const chosen = {}; // per type: last side chosen by the user, kept for a while when the limb leaves the picture
  const filt = (o) => new OneEuroVector(o);
  function update(limbs, t) {
    const used = new Set(); const now = t / 1000;
    for (const L of limbs) {
      const px = {}; for (const [k, p] of Object.entries(L.pts)) px[k] = p;
      const s = limbScale(L); if (!(s > 0)) continue;
      // same limb as before: joints of the same name are near each other
      let best = null, bd = Infinity;
      for (const T of tracks) { if (T.type !== L.type || used.has(T.id)) continue; const ks = Object.keys(px).filter((k) => T.px[k]); if (!ks.length) continue; const d = ks.reduce((a, k) => a + dist(px[k], T.px[k]), 0) / ks.length / s; if (d < bd) { bd = d; best = T; } }
      if (!best || bd > 0.22) { best = { id: nextId++, type: L.type, px: {}, f: {}, seenAt: {}, left: 0.5, born: t, sF: filt({ minCutoff: 0.8, beta: 4, dCutoff: 1 }), zF: {} }; tracks.push(best); const c = chosen[L.type]; if (c && t - c.t < rememberMs && !tracks.some((T) => T.type === L.type && override.has(T.id))) override.set(best.id, c.side); }
      used.add(best.id); const T = best; T.t = t; T.score = L.score; T.left += (L.left - 0.5) * 0.05 + (0.5 - T.left) * 0.002; T.hits = (T.hits ?? 0) + 1;
      T.scale = Math.exp(T.sF.filter([Math.log(s)], now)[0]);
      T.z = {}; for (const [b, z] of Object.entries(L.z)) T.z[b] = (T.zF[b] ||= filt({ minCutoff: 1, beta: 2, dCutoff: 1 })).filter([z], now)[0];
      const next = {};
      T.jump ||= {}; const shared = Object.keys(px).filter((k) => T.px[k]), med = (a) => a.sort((x, y) => x - y)[a.length >> 1] ?? 0;
      const mx = med(shared.map((k) => px[k].x - T.px[k].x)), my = med(shared.map((k) => px[k].y - T.px[k].y)); // the limb as a whole has moved by this much
      for (const [k, p] of Object.entries(px)) {
        const F = (T.f[k] ||= filt({ minCutoff: 1.5, beta: 40, dCutoff: 4 })); const old = T.px[k];
        if (t - (T.seenAt[k] ?? -1e9) > keepMs) F.reset();
        else if (old && Math.hypot(old.x + mx - p.x, old.y + my - p.y) > 0.1 * T.scale) { // two candidates taking turns: a joint moves over only after it was seen there three times
          const j = T.jump[k]; T.jump[k] = j && dist(j, p) < 0.08 * T.scale ? { x: p.x, y: p.y, n: j.n + 1 } : { x: p.x, y: p.y, n: 1 }; if (T.jump[k].n < 3) continue; F.reset(); delete T.jump[k];
        } else delete T.jump[k];
        const q = F.filter([p.x, p.y], now, p.inferred ? 0.35 : clamp(0.7 + p.s, 0.75, 1), T.scale); T.seenAt[k] = t; next[k] = { x: q[0], y: q[1], s: p.s, inferred: p.inferred, cut: p.cut };
      }
      // a joint missed in this frame moves along with the rest of the limb for a moment
      const both = Object.keys(next).filter((k) => T.px[k]); const dx = both.reduce((a, k) => a + next[k].x - T.px[k].x, 0) / (both.length || 1), dy = both.reduce((a, k) => a + next[k].y - T.px[k].y, 0) / (both.length || 1);
      for (const [k, p] of Object.entries(T.px)) if (!next[k] && t - (T.seenAt[k] ?? 0) < keepMs) next[k] = { ...p, x: p.x + dx, y: p.y + dy };
      T.px = next;
    }
    tracks = tracks.filter((T) => t - T.t < keepMs); for (const id of override.keys()) if (!tracks.some((T) => T.id === id)) override.delete(id);
    for (const T of tracks) if (override.has(T.id)) chosen[T.type] = { side: override.get(T.id), t };
    assignSides();
    return tracks;
  }
  function assignSides() {
    for (const type of ['arm', 'leg']) {
      const Ts = tracks.filter((T) => T.type === type).sort((a, b) => b.score * b.scale - a.score * a.scale); Ts.forEach((T, i) => { T.rank = i; });
      for (const T of Ts) { T.left = clamp(T.left, 0, 1); T.side = override.get(T.id) ?? (T.left > (T.side === 'left' ? 0.44 : 0.56) ? 'left' : 'right'); T.sure = override.has(T.id) || Math.abs(T.left - 0.5) > 0.2; }
      if (Ts.length >= 2 && Ts[0].side === Ts[1].side) { // two limbs of one person: the surer one decides
        const [a, b] = Ts, sure = (T) => (override.has(T.id) ? 2 : Math.abs(T.left - 0.5)); const loser = sure(a) >= sure(b) ? b : a, win = loser === a ? b : a; loser.side = win.side === 'left' ? 'right' : 'left';
      }
      if (Ts.length >= 2 && (Ts[0].sure || Ts[1].sure)) Ts[0].sure = Ts[1].sure = true;
    }
  }
  return {
    update, get tracks() { return tracks; },
    /** evidence for a side (weight 0..1) */
    vote(T, side, w) { T.left += ((side === 'left' ? 1 : 0) - T.left) * w; assignSides(); },
    /** the user says which side it is (the other limb of the same kind takes the other side) */
    setSide(id, side) { override.clear(); override.set(id, side); const T = tracks.find((q) => q.id === id); if (T) chosen[T.type] = { side, t: T.t }; assignSides(); },
    reset() { tracks = []; override.clear(); for (const k of Object.keys(chosen)) delete chosen[k]; },
  };
}

/**
 * Joints of one tracked limb in the camera frame (metres; +X right, +Y up, +Z toward the camera).
 * Bones that leave the picture are continued to their full length.
 * @returns {joint: [x, y, z]}
 */
export function liftLimb(T, { f, cx, cy }) {
  const ks = ORDER[T.type].filter((k) => T.px[k]); if (!ks.length || !(T.scale > 0)) return null;
  const px = {}; for (const k of ks) px[k] = { ...T.px[k] };
  // depth steps along the chain; the best-seen bone sits at the mean distance f / scale
  const chain = T.type === 'leg' ? [['hip', 'knee', 'th'], ['knee', 'ankle', 'sh']] : [['shoulder', 'elbow', 'ua'], ['elbow', 'wrist', 'fa'], ['wrist', 'hand', 'hd']];
  const L3 = (b) => LENGTH[b]; const Z = {}; const start = ks.includes(T.type === 'leg' ? 'ankle' : 'elbow') ? (T.type === 'leg' ? 'ankle' : 'elbow') : ks[0]; Z[start] = 0;
  for (let it = 0; it < 4; it++) for (const [a, c, b] of chain) { const d = clamp(T.z[b] ?? 0, -0.95, 0.95) * L3(b); if (a in Z && px[c] && !(c in Z)) Z[c] = Z[a] + d; if (c in Z && px[a] && !(a in Z)) Z[a] = Z[c] - d; }
  if (T.type === 'leg') {
    const d = clamp(T.z.ft ?? 0, -0.95, 0.95) * L3('ft'); const base = Z.ankle ?? 0; // the ankle lies ≈ ¼ of the way from heel to toe
    if (px.heel) Z.heel = base - 0.25 * d; if (px.toe) Z.toe = base + 0.75 * d;
  }
  for (const k of ks) Z[k] ??= 0;
  const seen = ks.filter((k) => !px[k].inferred); const mean = (seen.length ? seen : ks).reduce((a, k) => a + Z[k], 0) / (seen.length || ks.length);
  const D0 = f / T.scale; const depth = (k) => Math.max(0.05, D0 - (Z[k] - mean));
  for (const [a, c, b] of chain) for (const [from, to] of [[a, c], [c, a]]) { // continue cut bones
    const p = px[to], q = px[from]; if (!p?.inferred || !q || q.inferred) continue;
    const l = dist(p, q), full = L3(b) * Math.sqrt(1 - clamp(T.z[b] ?? 0, -0.92, 0.92) ** 2) * f / depth(from); if (l > 1 && full > l) { p.x = q.x + (p.x - q.x) * full / l; p.y = q.y + (p.y - q.y) * full / l; }
  }
  const out = {}; for (const k of ks) { const d = depth(k); out[k] = [(px[k].x - cx) * d / f, -(px[k].y - cy) * d / f, -d]; }
  return out;
}

const BODY = { arm: { shoulder: [11, 12], elbow: [13, 14], wrist: [15, 16] }, leg: { hip: [23, 24], knee: [25, 26], ankle: [27, 28], heel: [29, 30], toe: [31, 32] } };
/**
 * Which side of a body (33 normalised landmarks) a tracked limb lies on.
 * @returns 'left' | 'right' | null (no clear answer)
 */
export function sideFromBody(T, lm, W, H) {
  const d = [0, 1].map((s) => { let a = 0, n = 0; for (const [k, ids] of Object.entries(BODY[T.type])) { const p = T.px[k], l = lm[ids[s]]; if (!p || p.inferred || (l.visibility ?? 1) < 0.5) continue; a += Math.hypot(p.x - l.x * W, p.y - l.y * H); n++; } return n ? a / n / T.scale : Infinity; });
  const [l, r] = d; if (Math.min(l, r) > 0.12 || Math.max(l, r) < 2.2 * Math.min(l, r) + 0.03) return null;
  return l < r ? 'left' : 'right';
}
