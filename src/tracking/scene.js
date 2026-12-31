// =====================================================================
//  scene.js — what is in the picture: a person, or just an arm / a leg / a hand / a face?
//
//  MediaPipe's body, hand and face models were made for pictures that contain what they look for.
//  Shown something else they still answer: on 800 pictures of bare feet (200 photos × 4 rotations)
//  the hand model reported a hand in 18 %, the body model a whole person in 19 %, the face model a
//  face in 8 %. The part
//  model (limbDecode.js) says what is really there; this module turns that into one decision.
//
//  Pure, no DOM. Positions normalised to the frame (0..1).
// =====================================================================
const near = (peaks, x, y, r, ax) => { let b = 0; for (const p of peaks || []) { const d = Math.hypot((p.x - x) * ax, p.y - y); if (d < r) b = Math.max(b, p.s * (1 - 0.4 * d / r)); } return b; };

/** body tracker joints ↔ part model joints */
const CHECK = [[11, 'shoulder'], [12, 'shoulder'], [13, 'elbow'], [14, 'elbow'], [15, 'wrist'], [16, 'wrist'], [23, 'hip'], [24, 'hip'], [25, 'knee'], [26, 'knee'], [27, 'ankle'], [28, 'ankle']];

/**
 * How much of the body tracker's answer the part model confirms.
 * @param lm 33 normalised landmarks  @param parts {peaks: {joint: [{x, y, s}]}, evidence} (normalised)
 * @returns {ratio: confirmed share of the joints claimed to be in view, claimed: how many (weighted), trunk: bool, joints: index → 0..1}
 */
export function verifyBody(lm, parts, aspect = 1) {
  if (!lm || !parts) return { ratio: 0, trunk: false, joints: {} };
  const s = Math.max(0.06, Math.hypot((lm[11].x - lm[12].x) * aspect, lm[11].y - lm[12].y), 0.7 * Math.hypot((lm[11].x + lm[12].x - lm[23].x - lm[24].x) / 2 * aspect, (lm[11].y + lm[12].y - lm[23].y - lm[24].y) / 2));
  const r = Math.min(0.22, 0.45 * s); let n = 0, ok = 0; const joints = {};
  for (const [i, k] of CHECK) {
    const l = lm[i]; if (l.x < 0.01 || l.x > 0.99 || l.y < 0.01 || l.y > 0.99 || (l.visibility ?? 1) < 0.5) continue;
    const c = near(parts.peaks[k], l.x, l.y, r, aspect); joints[i] = c; const w = i <= 12 || i === 23 || i === 24 ? 1.5 : 1; n += w; if (c > 0.15) ok += w;
  }
  const head = lm[0]; let headOk = null; if (head.x > 0 && head.x < 1 && head.y > 0 && head.y < 1 && (head.visibility ?? 1) > 0.5) headOk = near(parts.peaks.head, (lm[2].x + lm[5].x + lm[7].x + lm[8].x) / 4, (lm[2].y + lm[5].y + lm[7].y + lm[8].y) / 4, r, aspect) > 0.15;
  if (headOk !== null) { n += 2; if (headOk) ok += 2; }
  return { ratio: n ? ok / n : 0, claimed: n, trunk: parts.evidence.tr > 0.015, head: headOk, joints };
}

/**
 * Is there a hand (and not a foot) where the hand model says so? landmarks: 21 normalised points.
 * @param min evidence needed: low for a hand on the wrist of a confirmed body, higher for a hand on its own
 */
export function verifyHand(landmarks, parts, aspect = 1, min = 0.25) {
  if (!parts) return true;
  const c = [0, 5, 9, 13, 17].reduce((a, i) => [a[0] + landmarks[i].x / 5, a[1] + landmarks[i].y / 5], [0, 0]); const r = Math.max(0.06, 1.3 * Math.hypot((landmarks[0].x - landmarks[9].x) * aspect, landmarks[0].y - landmarks[9].y));
  const h = Math.max(near(parts.peaks.hand, c[0], c[1], r, aspect), near(parts.peaks.wrist, landmarks[0].x, landmarks[0].y, r, aspect)), f = Math.max(...['heel', 'toe', 'ankle'].map((k) => near(parts.peaks[k], c[0], c[1], 1.3 * r, aspect)));
  return h > min && h > 0.8 * f;
}

/** part of the picture (px) with the body the tracker claims, so that small people are looked at closely; null = everything */
export function bodyRegion(lm, W, H) {
  const P = (lm || []).filter((p) => (p.visibility ?? 1) > 0.4 && p.x > -0.05 && p.x < 1.05 && p.y > -0.05 && p.y < 1.05); if (P.length < 3) return null;
  let x0 = Math.min(...P.map((p) => p.x * W)), x1 = Math.max(...P.map((p) => p.x * W)), y0 = Math.min(...P.map((p) => p.y * H)), y1 = Math.max(...P.map((p) => p.y * H)); const m = 0.22 * Math.max(x1 - x0, y1 - y0);
  x0 = Math.max(0, x0 - m); y0 = Math.max(0, y0 - m); x1 = Math.min(W, x1 + m); y1 = Math.min(H, y1 + m);
  return (x1 - x0) * (y1 - y0) > 0.7 * W * H ? null : { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

/** how much of a whole person is there: 0 … 4 */
export const personEvidence = (e) => (e.head > 0.35 ? 1 : 0) + (e.shoulder > 0.32 ? 1 : 0) + (e.tr > 0.02 ? 1 : 0) + (e.hip > 0.25 ? 0.5 : 0);

/**
 * update({parts, body: verifyBody() result, null = the body tracker was not asked or found nobody}, part)
 *   part: chosen by the user ('auto' | 'body' | 'arm' | 'leg' | 'hand' | 'face')
 *   hand: the hand model has just found a hand on the limb
 *   close: `parts` shows only the surroundings of the tracked limb
 *   note: only remember this look, decide with the next one
 *   parts.who: 'limb' | 'person' = the model that was asked (limbNet.js); missing = one model for both
 *   → 'body' | 'arm' | 'leg' | 'hand' | 'face' | 'none'
 */
export function createSceneDecider() {
  let cur = 'none', cand = null, n = 0, H = [], P = [], empty = 0; // the last looks, newest last: H by the limb model, P by the person model
  const best = (L, t) => Math.max(0, ...(L || []).filter((l) => l.type === t).map((l) => l.score));
  const mean = (L, f) => (L.length ? L.reduce((a, h) => a + f(h), 0) / L.length : 0);
  // One look is often wrong: when the phone shakes a little, the same foot is "leg 0.42, arm 0.25" now and "leg 0.31, arm 0.51"
  // three looks later. So looks are collected and the balance of the last dozen decides, not the majority of the last few.
  function remember(parts) {
    const h = { arm: best(parts.limbs, 'arm'), leg: best(parts.limbs, 'leg'), e: parts.evidence, far: !!parts.far };
    if (parts.who !== 'limb') { P.push(h); if (P.length > 4) P.shift(); } if (parts.who === 'person') return; empty = Math.max(h.arm, h.leg) < 0.15 ? empty + 1 : 0;
    if (empty > 5) H = H.slice(-5); H.push(h); if (H.length > 12) H.shift();
  }
  /** what the looks from one distance say */
  function seen(L) {
    const e = (j) => mean(L, (h) => h.e[j] || 0), arm = mean(L, (h) => h.arm), late = L.slice(-3);
    return { n: L.length, arm, leg: mean(L, (h) => h.leg), sure: arm + 0.6 * (e('wrist') + e('hand')), armArea: 0.01 + e('fa') + e('ua') + e('hd'), legArea: 0.01 + e('sh') + e('ft'), late: Math.max(mean(late, (h) => h.arm), mean(late, (h) => h.leg)) };
  }
  /** arm or leg? 'arm' | 'leg' | null = not sure */
  function limbNow(hand) {
    // a limb that fills the picture is often recognised only from farther away, a small one only close up: the better view counts
    // – unless the close view has seen skin of the other kind: then the far view has nothing to say
    const near = seen(H.filter((h) => !h.far)), far = seen(H.filter((h) => h.far)); if (near.n || (cur !== 'arm' && cur !== 'leg')) { if (near.legArea < 1.1 * near.armArea) far.leg = 0; if (near.armArea < 0.6 * near.legArea) far.arm = 0; }
    const V = [near, far].filter((v) => v.n >= 2 && v.late >= 0.2 && Math.max(v.arm, v.leg) > 0); if (!V.length) return null;
    const k = H.length, A = V.reduce((a, v) => (v.arm > a.arm ? v : a)), arm = A.arm, leg = Math.max(...V.map((v) => v.leg));
    // Feet are taken for arms far more often than arms for legs; such a "hand" has hardly any wrist or knuckles.
    const armOk = arm > (hand ? 0.3 : 0.35) && A.sure > (hand ? 0.56 : cur === 'arm' ? 0.58 : 0.64);
    // On real arms hardly anything looks like a leg; on feet that pass for an arm for a moment the leg never quite goes away.
    const clear = armOk && arm > (hand ? leg : 2 * leg + (cur === 'arm' ? 0 : 0.1)); // fingers found by the hand model settle it
    if (cur === 'leg') return clear && k >= 8 ? 'arm' : leg > 0.18 ? 'leg' : clear ? 'arm' : null;
    const pArm = mean(P, (h) => h.arm); if (pArm > 0.3 && pArm > mean(P, (h) => h.leg) + 0.1 && arm > 0.1) return clear ? 'arm' : null; // the person model is sure of an arm and the limb model sees some of it
    if (leg > 0.25 && leg > arm + (cur === 'arm' ? 0.02 : Math.max(0, 0.08 - 0.01 * k))) return 'leg';
    return clear ? 'arm' : null;
  }
  /** a hand that fills the picture without a forearm is shown by the hand model alone */
  function handAlone(e) {
    const m = (k) => mean(H, (h) => h.e[k]), was = cur === 'hand' ? 0.6 : 1; // the limb model: large hand areas, and nothing of an arm or a foot
    if (H.length > 1 && m('hd') > 0.1 * was && m('fa') + m('ua') < 0.02 && m('ft') + m('sh') < 0.01 && mean(H, (h) => h.leg) < 0.15) return true;
    if (P.length < 2 || Math.max(e.fa, e.ua) > 0.012) return false; const arm = mean(P, (h) => h.arm), leg = mean(P, (h) => h.leg);
    const foot = mean(H, (h) => Math.max(h.leg > 0.25 ? 1 : 0, (h.e.ft + h.e.sh) / 0.05)); // soles of feet are the usual mistake: the limb model knows them
    return arm > 0.38 * was && arm + 0.6 * (e.wrist + e.hand) > 0.7 * was && arm > 2 * leg + 0.1 && foot < 0.5;
  }
  function vote({ parts, body, hand = false, close = false }) {
    const limb = limbNow(hand); if (close) return limb || cur; // a close look at one limb can only tell arm from leg
    const e = body || !P.length ? parts.evidence : Object.fromEntries(Object.keys(parts.evidence).map((k) => [k, mean(P, (h) => h.e[k])])), person = personEvidence(e);
    if (body && body.claimed >= 4 && body.ratio >= (cur === 'body' ? 0.35 : 0.5) && person >= (cur === 'body' ? 0.5 : cur === 'none' ? 1 : 2) && (cur !== 'leg' || e.head > 0.3)) return 'body'; // no going back and forth for a pair of legs
    if (!body && P.length && person >= 2 && (cur !== 'leg' || e.head > 0.3)) return 'body';
    if (e.head > 0.45 && mean(H.slice(-4), (h) => Math.max(h.arm, h.leg)) < 0.4) return 'face';
    if (handAlone(e)) return 'hand';
    return limb || 'none';
  }
  return {
    update(x, part = 'auto') {
      if (part !== 'auto') { cur = part; cand = null; return cur; }
      if (!x.parts) return cur;
      if (x.close && cur !== 'arm' && cur !== 'leg') return cur;
      remember(x.parts); if (x.note || (cur === 'none' && !x.body && H.length + (x.parts.who ? P.length : 0) < 3)) return cur; // look three times before showing anything
      const v = vote(x);
      if (v === cur) { cand = null; n = 0; return cur; }
      if (v === cand) n++; else { cand = v; n = 1; }
      if (n >= (cur === 'none' ? (x.body ? 2 : 1) : v === 'none' ? 3 : x.close ? 1 : cur === 'body' && x.body && x.parts.who ? 3 : cur === 'body' && !x.body && !x.parts.who ? 1 : 2)) { cur = v; cand = null; n = 0; }
      return cur;
    },
    get current() { return cur; }, reset() { cur = 'none'; cand = null; n = 0; H = []; P = []; empty = 0; },
  };
}
