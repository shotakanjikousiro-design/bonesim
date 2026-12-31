// =====================================================================
//  viewfinder.js — what is drawn around the bones on the camera picture
//   * drawShade(): dark silhouette under the bones, so the body seems to become transparent while
//     the surroundings stay visible. Built from the tracked joints (no segmentation model needed,
//     always exactly in step with the bones); CSS blurs its edge.
//   * fieldOf(): the "light field" — box around everything recognised + side markers R / L
//   * describe(), coach(): what is recognised / the one thing to change right now
//  Pure functions of a tracker result (canvas context passed in).
// =====================================================================
import { landmarkOk, FRAMINGS } from '../tracking/closeup.js';
import { bodyScalePx } from '../tracking/roi.js';

const FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const LIMBS = [[11, 13, 0.12], [13, 15, 0.095], [12, 14, 0.12], [14, 16, 0.095], [23, 25, 0.185], [25, 27, 0.125], [24, 26, 0.185], [26, 28, 0.125], [29, 31, 0.1], [30, 32, 0.1], [27, 29, 0.09], [28, 30, 0.09]];
/** limb parts for the shade: [from, to, width in m] */
const LIMB_PARTS = { arm: [['shoulder', 'elbow', 0.12], ['elbow', 'wrist', 0.095], ['wrist', 'hand', 0.1]], leg: [['hip', 'knee', 0.17], ['knee', 'ankle', 0.12], ['ankle', 'heel', 0.09], ['ankle', 'toe', 0.1], ['heel', 'toe', 0.1]] };
const CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [0, 17, 18, 19, 20]];
const inPicture = (l, v = 0.25) => landmarkOk(l, v, 0.04);
const handLen = (P) => Math.max(Math.hypot(P[0][0] - P[9][0], P[0][1] - P[9][1]), 1.1 * Math.hypot(P[5][0] - P[17][0], P[5][1] - P[17][1]));

/** visible head outline in pixels: face tracker's oval widened to the skull, or a circle from the pose's face points */
function headOutline(res, W, H, s) {
  const F = res.faceLandmarks;
  if (F) {
    const P = FACE_OVAL.map((i) => [F[i].x * W, F[i].y * H]); const top = P[0], chin = P[18];
    const up = [top[0] - chin[0], top[1] - chin[1]], l2 = up[0] ** 2 + up[1] ** 2 || 1;
    return P.map(([x, y]) => { const t = ((x - chin[0]) * up[0] + (y - chin[1]) * up[1]) / l2, c = [chin[0] + up[0] * t, chin[1] + up[1] * t]; const k = 0.28 * Math.max(0, t - 0.3); // hair and skull cap
      return [c[0] + (x - c[0]) * (1.04 + 0.12 * t) + up[0] * k, c[1] + (y - c[1]) * (1.04 + 0.12 * t) + up[1] * k]; });
  }
  const n = res.landmarks2D?.normalized; if (!n || !inPicture(n[0], 0.4) || !s) return null;
  const ids = [0, 2, 5, 7, 8]; const c = ids.reduce((a, i) => [a[0] + n[i].x * W / 5, a[1] + n[i].y * H / 5], [0, 0]); c[1] -= 0.03 * s;
  return Array.from({ length: 20 }, (_, i) => [c[0] + 0.105 * s * Math.cos(i * Math.PI / 10), c[1] + 0.135 * s * Math.sin(i * Math.PI / 10)]);
}

export function drawShade(g, res, W, H) {
  const c = g.canvas; const k = c.width / W; g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, c.width, c.height); if (!res?.detected) return;
  g.setTransform(k, 0, 0, k, 0, 0); g.fillStyle = g.strokeStyle = '#03101a'; g.lineCap = g.lineJoin = 'round';
  const n = res.landmarks2D?.normalized, s = n ? bodyScalePx(n, W, H) : 0; const P = (i) => [n[i].x * W, n[i].y * H];
  const poly = (pts, w = 0) => { g.beginPath(); pts.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.closePath(); g.fill(); if (w) { g.lineWidth = w; g.stroke(); } };
  if (s) {
    if (inPicture(n[11]) && inPicture(n[12])) {
      // hips outside the picture: the trunk continues straight down from the shoulders
      const hips = inPicture(n[23], 0.1) && inPicture(n[24], 0.1) ? [P(23), P(24)] : [[P(11)[0], P(11)[1] + 0.5 * s], [P(12)[0], P(12)[1] + 0.5 * s]];
      poly([P(11), hips[0], hips[1], P(12)], 0.14 * s);
      const m = [(P(11)[0] + P(12)[0]) / 2, (P(11)[1] + P(12)[1]) / 2], h = [(P(9)[0] + P(10)[0]) / 2, (P(9)[1] + P(10)[1]) / 2];
      g.lineWidth = 0.13 * s; g.beginPath(); g.moveTo(...m); g.lineTo(...h); g.stroke();
    }
    for (const [a, b, w] of LIMBS) if (inPicture(n[a]) && inPicture(n[b])) { g.lineWidth = w * s; g.beginPath(); g.moveTo(...P(a)); g.lineTo(...P(b)); g.stroke(); }
  }
  for (const L of res.limbs || []) for (const [a, b, w] of LIMB_PARTS[L.type]) {
    const p = L.px[a], q = L.px[b]; if (!p || !q) continue; g.lineWidth = w * L.scale; g.beginPath(); g.moveTo(p.x, p.y); g.lineTo(q.x, q.y); g.stroke();
  }
  const head = headOutline(res, W, H, s); if (head) poly(head);
  for (const h of res.hands || []) {
    const Q = h.landmarks2D.map((l) => [l.x * W, l.y * H]); const len = handLen(Q); g.lineWidth = 0.24 * len;
    for (const ch of CHAINS) { g.beginPath(); ch.forEach((i, j) => (j ? g.lineTo(...Q[i]) : g.moveTo(...Q[i]))); g.stroke(); }
    poly([Q[0], Q[1], Q[5], Q[9], Q[13], Q[17]], 0.3 * len);
  }
}

/** @returns {x0, y0, x1, y1 (px of the un-mirrored picture), left: 'R'|'L'|'' marker at the picture's left edge, right: …} or null */
export function fieldOf(res, W, H) {
  if (!res?.detected) return null;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity; const add = (x, y, r = 0) => { x0 = Math.min(x0, x - r); x1 = Math.max(x1, x + r); y0 = Math.min(y0, y - r); y1 = Math.max(y1, y + r); };
  const n = res.landmarks2D?.normalized, s = n ? bodyScalePx(n, W, H) : 0;
  if (s) for (let i = 11; i < 33; i++) if (inPicture(n[i], 0.4)) add(n[i].x * W, n[i].y * H, 0.09 * s);
  for (const p of headOutline(res, W, H, s) || []) add(...p);
  for (const h of res.hands || []) { const Q = h.landmarks2D.map((l) => [l.x * W, l.y * H]); const r = 0.2 * handLen(Q); for (const q of Q) add(q[0], q[1], r); }
  for (const L of res.limbs || []) for (const p of Object.values(L.px)) if (!p.inferred) add(p.x, p.y, 0.07 * L.scale);
  if (!Number.isFinite(x0)) return null;
  let left = '', right = '';
  const pair = (l, r) => { if (Math.abs(l - r) < 0.02) return; left = r < l ? 'R' : 'L'; right = r < l ? 'L' : 'R'; };
  if (res.limbs) {
    const mark = (L) => (L.side === 'left' ? 'L' : 'R') + (L.sure ? '' : '?'), mid = (L) => { const v = Object.values(L.px); return v.reduce((a, p) => a + p.x, 0) / v.length; };
    const Ls = [...res.limbs].sort((a, b) => mid(a) - mid(b)); if (Ls.length) left = mark(Ls[0]); if (Ls.length > 1) right = mark(Ls[1]);
  } else if (n && inPicture(n[11], 0.4) && inPicture(n[12], 0.4)) pair(n[11].x, n[12].x);
  else if (n && inPicture(n[23], 0.4) && inPicture(n[24], 0.4)) pair(n[23].x, n[24].x);
  else if (res.faceLandmarks) pair(res.faceLandmarks[454].x, res.faceLandmarks[234].x);
  else if (res.hands?.length === 1) left = res.hands[0].side === 'left' ? 'L' : 'R';
  else if (res.hands?.length === 2) { const a = res.hands.find((h) => h.side === 'left'), b = res.hands.find((h) => h.side === 'right'); if (a && b) pair(a.landmarks2D[9].x, b.landmarks2D[9].x); }
  const c = (v, m) => Math.min(m, Math.max(0, v));
  return { x0: c(x0, W), y0: c(y0, H), x1: c(x1, W), y1: c(y1, H), left, right };
}

/** short label: 上半身と両手, 右手, 顔（開口 12°） … */
export function describe(res) {
  if (!res?.detected) return '';
  if (res.limbs) {
    const type = res.limbs[0].type; if (res.limbs.length > 1) return type === 'arm' ? '両腕' : '両脚';
    const L = res.limbs[0], side = !L.sure ? '' : L.side === 'left' ? '左' : '右'; const has = (k) => L.px[k] && !L.px[k].inferred;
    return side + (type === 'arm' ? '腕' : has('knee') || has('hip') || !has('toe') ? '脚' : '足');
  }
  const hs = (res.hands || []).filter((h) => h.cameraPoints).map((h) => h.side);
  const hand = hs.length > 1 ? '両手' : hs[0] === 'left' ? '左手' : hs[0] === 'right' ? '右手' : '';
  if (res.framing === 'hand') return hand;
  const base = res.framing && res.framing !== 'none' ? FRAMINGS[res.framing].label : '';
  const open = res.jaw?.open > 3 ? `（開口 ${res.jaw.open.toFixed(0)}°）` : '';
  return [base, hand].filter(Boolean).join('と') + open;
}

/** the single most useful thing to change, or '' */
export function coach(res, { part = 'auto', luma = 128, lostMs = 0 } = {}) {
  const pm = res?.info?.partModel; // without the part model an arm or a leg alone cannot be told from a hand
  if (part === 'arm' || part === 'leg') { if (pm === 'loading') return '腕・脚の認識を準備しています'; if (pm === 'failed') return 'この端末では腕・脚の認識を起動できませんでした'; }
  if (!res?.detected) {
    if (lostMs < 1500) return '';
    if (luma < 35) return '暗くて認識できません。明るい場所で映してください';
    if (part === 'auto' && lostMs > 6000) return '認識できないときは、下で「腕」「脚」などを選んでください';
    return { auto: '体、腕、脚、手、顔のどれかを映してください', body: '頭から足先まで入るように離れてください', arm: '肘か手首が入るように腕を映してください', leg: '膝か足首が入るように脚を映してください', hand: '指先から手首まで入るように手を映してください', face: '顔を正面から映してください' }[part];
  }
  if (res.limbs?.length && res.limbs.some((L) => !L.sure && L.hits < 90)) return '左右が違うときは R / L を押してください';
  const n = res.landmarks2D?.normalized;
  if (part === 'body' && n) {
    const out = (ids) => ids.every((i) => n[i].y > 1.0);
    if (out([27, 28])) return '足先まで入るように、もう少し離れてください';
    if (n[0].y < 0) return '頭が切れています。少し離れるか、カメラを上に向けてください';
  }
  for (const h of res.hands || []) {
    const cut = h.landmarks2D.filter((l) => l.x < 0 || l.x > 1 || l.y < 0 || l.y > 1).length;
    if (cut > 3 && (part === 'hand' || res.framing === 'hand')) return '手が画面からはみ出しています。少し離してください';
  }
  if (luma < 35) return '暗いため、ずれやすくなっています';
  return '';
}
