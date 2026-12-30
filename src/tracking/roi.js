// =====================================================================
//  roi.js — magnified crops for the hand and face models
//
//  The hand detector looks at the whole frame shrunk to 192 × 192 px and the face detector at
//  128 × 128 px. When a person is in view from head to foot, a hand is then ≈ 10 px large and is
//  missed. The body tracker already knows where wrists and head are, so we cut these regions out
//  of the full-resolution frame, enlarge them, and map the results back.
//
//  Pure geometry (no DOM, no MediaPipe): tracker.js does the drawing.
// =====================================================================

const ok = (l, v = 0.3) => !!l && Math.min(l.visibility ?? 1, l.presence ?? 1) >= v && l.x > -0.02 && l.x < 1.02 && l.y > -0.02 && l.y < 1.02;

/** image scale of the person (px per metre): the largest estimate wins, because foreshortening only shrinks */
export function bodyScalePx(lm, W, H) {
  const P = (i) => [lm[i].x * W, lm[i].y * H]; const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const m = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; const c = [];
  if (ok(lm[11]) && ok(lm[12])) c.push(d(P(11), P(12)) / 0.36);
  if ([11, 12, 23, 24].every((i) => ok(lm[i]))) c.push(d(m(P(11), P(12)), m(P(23), P(24))) / 0.5);
  for (const [a, b, l] of [[11, 13, 0.29], [12, 14, 0.29], [13, 15, 0.26], [14, 16, 0.26]]) if (ok(lm[a]) && ok(lm[b])) c.push(d(P(a), P(b)) / l);
  if (ok(lm[7]) && ok(lm[8])) c.push(d(P(7), P(8)) / 0.155);
  return c.length ? Math.max(...c) : 0;
}

/** square (cx, cy, size in px) around each hand whose wrist the body tracker sees */
export function handRois(lm, W, H) {
  if (!lm) return [];
  const s = bodyScalePx(lm, W, H); if (!(s > 0)) return [];
  const size = Math.max(0.46 * s, 0.05 * Math.max(W, H)); const out = [];
  for (const [side, wr, kn] of [['left', 15, [17, 19]], ['right', 16, [18, 20]]]) {
    const w = lm[wr]; if (!ok(w)) continue;
    const k = [(lm[kn[0]].x + lm[kn[1]].x) / 2, (lm[kn[0]].y + lm[kn[1]].y) / 2];
    out.push({ side, cx: (w.x + (k[0] - w.x) * 0.9) * W, cy: (w.y + (k[1] - w.y) * 0.9) * H, size });
  }
  return out;
}

/**
 * Lay the hand squares out on one 2 : 1 canvas: subject's left hand in the left tile, right hand in
 * the right one (fixed places keep the model's frame-to-frame tracking alive). Hands close to each
 * other share one wide crop, so neither is seen twice.
 * @returns {tiles: [{sx, sy, sw, sh (source px), dx, dy, dw, dh (canvas px)}]}
 */
export function layoutHandTiles(rois, tile = 256) {
  if (rois.length === 2) {
    const [a, b] = rois; const dx = Math.abs(a.cx - b.cx), dy = Math.abs(a.cy - b.cy);
    if (Math.max(dx, dy) < 0.85 * a.size) {
      const h = Math.max(a.size, dy + a.size * 0.9, (dx + a.size) / 2), cx = (a.cx + b.cx) / 2, cy = (a.cy + b.cy) / 2;
      return { tiles: [{ sx: cx - h, sy: cy - h / 2, sw: 2 * h, sh: h, dx: 0, dy: 0, dw: 2 * tile, dh: tile }] };
    }
  }
  return { tiles: rois.map((r) => ({ sx: r.cx - r.size / 2, sy: r.cy - r.size / 2, sw: r.size, sh: r.size, dx: r.side === 'left' ? 0 : tile, dy: 0, dw: tile, dh: tile })) };
}

/** landmarks normalised to the crop canvas (cw × ch) → normalised to the frame (W × H); null if they straddle two tiles */
export function unmapLandmarks(lms, tiles, cw, ch, W, H) {
  let mx = 0; for (const l of lms) mx += l.x * cw; mx /= lms.length;
  const t = tiles.find((q) => mx >= q.dx && mx <= q.dx + q.dw); if (!t) return null;
  const slack = 0.12 * t.dw; if (lms.some((l) => l.x * cw < t.dx - slack || l.x * cw > t.dx + t.dw + slack)) return null;
  const kx = t.sw / t.dw, ky = t.sh / t.dh;
  return lms.map((l) => ({ ...l, x: (t.sx + (l.x * cw - t.dx) * kx) / W, y: (t.sy + (l.y * ch - t.dy) * ky) / H, z: (l.z ?? 0) * cw * kx / W }));
}

/** square around the head, or null when the head already fills enough of the frame (or is not in view) */
export function faceRoi(lm, W, H) {
  if (!lm || ![0, 2, 5].some((i) => ok(lm[i], 0.4))) return null;
  const s = bodyScalePx(lm, W, H); const size = 0.42 * s; if (!(size > 0) || size > 0.6 * Math.min(W, H)) return null;
  const ids = [0, 2, 5, 7, 8]; const c = ids.reduce((a, i) => [a[0] + lm[i].x / 5, a[1] + lm[i].y / 5], [0, 0]);
  return { sx: c[0] * W - size / 2, sy: c[1] * H - size / 2, sw: size, sh: size };
}

/** drop a hand reported twice (both crops can contain the same hand): keep the surer one */
export function dedupeHands(hands, W, H) {
  const out = []; const d = (a, b) => Math.hypot((a.x - b.x) * W, (a.y - b.y) * H);
  for (const h of [...hands].sort((a, b) => (b.handedness?.[0]?.score ?? 1) - (a.handedness?.[0]?.score ?? 1))) {
    const L = h.landmarks, len = Math.max(d(L[0], L[9]), d(L[5], L[17]) * 1.2);
    if (!out.some((o) => (d(o.landmarks[0], L[0]) + d(o.landmarks[9], L[9])) / 2 < 0.45 * len)) out.push(h);
  }
  return out;
}

/** shift landmarks found on an earlier frame by how far their body point has moved since (normalised units) */
export const shiftLandmarks = (lms, dx, dy) => lms.map((l) => ({ ...l, x: l.x + dx, y: l.y + dy }));
