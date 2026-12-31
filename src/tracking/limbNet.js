// =====================================================================
//  limbNet.js — main-thread side of the part model: cut a region out of the frame, send it to the
//  worker, return joints / limbs in frame pixels. One request at a time (`busy`).
// =====================================================================
import { loadBinary } from '../shared/binAsset.js';

// Two models of the same shape. The one trained longer on single arms, legs and feet is much better at those but has
// forgotten bare hands and small people; the earlier one still knows them. Each is asked about what it knows.
const MODELS = { limb: new URL('../../models/limbnet.onnx', import.meta.url).href, person: new URL('../../models/limbnet_person.onnx', import.meta.url).href };
/** input sizes (multiples of 32) with about the same number of pixels */
const SIZES = [[160, 256], [192, 224], [192, 192], [224, 192], [256, 160]];
export const CELL = 4; // input pixels per output cell
/** size of the picture in a look from farther away */
const FAR = 0.65;

/** a second try after a moment: on phones memory of a page that has just been closed is given back late */
export async function createLimbNet(opts = {}) {
  try { return await startNet(opts); } catch (e) { opts.onStatus?.(`part model: ${e.message}; trying again`); await new Promise((r) => { setTimeout(r, 1200); }); return startNet(opts); }
}

async function startNet({ onStatus } = {}) {
  const worker = new Worker(new URL('./limbWorker.js', import.meta.url), { type: 'module' });
  let waiting = null, seq = 0, ms = 0, dead = false; const bins = await Promise.all(Object.values(MODELS).map((u) => loadBinary(u))).catch((e) => { worker.terminate(); throw e; });
  await new Promise((res, rej) => {
    const timer = setTimeout(() => rej(new Error('timeout')), 60000);
    worker.onerror = (e) => { clearTimeout(timer); rej(new Error(e.message || 'worker failed')); };
    worker.onmessage = ({ data }) => { clearTimeout(timer); if (data.type === 'ready') res(); else rej(new Error(data.message)); };
    const copies = bins.map((b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); worker.postMessage({ type: 'init', models: Object.fromEntries(Object.keys(MODELS).map((k, i) => [k, copies[i]])) }, copies);
  }).catch((e) => { worker.terminate(); throw e; });
  worker.onerror = () => { dead = true; waiting?.(null); waiting = null; };
  worker.onmessage = ({ data }) => { if (data.type === 'error') onStatus?.(`part model: ${data.message}`); const w = waiting; waiting = null; w?.(data.type === 'result' ? data : null); };
  const canvas = document.createElement('canvas'); const g = canvas.getContext('2d', { alpha: false, willReadFrequently: true });

  /**
   * @param src canvas / video with the frame (W × H px)
   * @param region {x, y, w, h} in frame px (default: everything); may reach beyond the frame
   * @param who 'limb': which arm or leg is there, and where; 'person': is there a hand, a face, a whole person
   * @param mirror look at the mirrored picture (results are mirrored back): a second opinion
   * @param far step back: the whole picture made smaller, its border pixels drawn out to fill the rest. A foot or an
   *   arm that fills the picture is often recognised only like this
   */
  async function detect(src, W, H, region = null, { who = 'limb', mirror = false, far = false } = {}) {
    if (waiting || dead) return null; far = far && !region; const m = far ? 0.5 * (1 / FAR - 1) : 0;
    const r = region ?? { x: -m * W, y: -m * H, w: W / (far ? FAR : 1), h: H / (far ? FAR : 1) }; const a = r.w / r.h;
    const [w, h] = SIZES.reduce((b, s) => (Math.abs(Math.log(s[0] / s[1] / a)) < Math.abs(Math.log(b[0] / b[1] / a)) ? s : b));
    const k = Math.min(w / r.w, h / r.h), dx = (w - r.w * k) / 2, dy = (h - r.h * k) / 2;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    g.fillStyle = '#727272'; g.setTransform(1, 0, 0, 1, 0, 0); g.fillRect(0, 0, w, h); if (mirror) g.setTransform(-1, 0, 0, 1, w, 0); const x0 = dx - r.x * k, y0 = dy - r.y * k, x1 = x0 + W * k, y1 = y0 + H * k;
    if (far) for (const [sx, sw, X0, X1] of [[0, 1, dx, x0], [0, W, x0, x1], [W - 1, 1, x1, w - dx]]) for (const [sy, sh, Y0, Y1] of [[0, 1, dy, y0], [0, H, y0, y1], [H - 1, 1, y1, h - dy]]) if (sw === 1 || sh === 1) g.drawImage(src, sx, sy, sw, sh, X0 - 0.5, Y0 - 0.5, X1 - X0 + 1, Y1 - Y0 + 1);
    g.drawImage(src, 0, 0, W, H, x0, y0, W * k, H * k);
    const pixels = g.getImageData(0, 0, w, h).data.buffer; const id = ++seq;
    const res = await new Promise((ok) => { waiting = ok; worker.postMessage({ type: 'run', id, who, w, h, pixels }, [pixels]); });
    if (!res) return null; ms = ms ? ms + (res.ms - ms) * 0.2 : res.ms;
    const X = (x) => ((mirror ? w - x * CELL : x * CELL) - dx) / k + r.x, Y = (y) => (y * CELL - dy) / k + r.y;
    for (const L of res.limbs) { for (const p of Object.values(L.pts)) { p.x = X(p.x); p.y = Y(p.y); } L.extent = L.extent * CELL / k; if (mirror) L.left = 1 - L.left; }
    const peaks = {}; for (const [n, ps] of Object.entries(res.peaks)) peaks[n] = ps.map((p) => ({ x: X(p.x) / W, y: Y(p.y) / H, s: p.s }));
    return { limbs: res.limbs, evidence: res.evidence, peaks, who, full: !region, far, region, ms: res.ms, at: performance.now() };
  }
  return { detect, get busy() { return !!waiting; }, get ms() { return ms; }, get ok() { return !dead; }, dispose() { dead = true; worker.terminate(); } };
}

/** square around a tracked limb, a little larger than the limb, not smaller than ⅓ of the frame */
export function limbRegion(T, W, H) {
  const ps = Object.values(T.px).filter((p) => !p.inferred || p.cut); if (!ps.length) return null;
  const x0 = Math.min(...ps.map((p) => p.x)), x1 = Math.max(...ps.map((p) => p.x)), y0 = Math.min(...ps.map((p) => p.y)), y1 = Math.max(...ps.map((p) => p.y));
  const s = Math.max(Math.max(x1 - x0, y1 - y0) * 1.5, 0.3 * T.scale, 0.34 * Math.max(W, H)); if (s > 0.9 * Math.max(W, H)) return null;
  return { x: (x0 + x1 - s) / 2, y: (y0 + y1 - s) / 2, w: s, h: s };
}
