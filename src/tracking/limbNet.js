// =====================================================================
//  limbNet.js — main-thread side of the part model: cut a region out of the frame, send it to the
//  worker, return joints / limbs in frame pixels. One request at a time (`busy`).
// =====================================================================
import { loadBinary } from '../shared/binAsset.js';

const MODEL = new URL('../../models/limbnet.onnx', import.meta.url).href;
/** input sizes (multiples of 32) with about the same number of pixels */
const SIZES = [[160, 256], [192, 224], [192, 192], [224, 192], [256, 160]];
export const CELL = 4; // input pixels per output cell

/** a second try after a moment: on phones memory of a page that has just been closed is given back late */
export async function createLimbNet(opts = {}) {
  try { return await startNet(opts); } catch (e) { opts.onStatus?.(`part model: ${e.message}; trying again`); await new Promise((r) => { setTimeout(r, 1200); }); return startNet(opts); }
}

async function startNet({ onStatus } = {}) {
  const worker = new Worker(new URL('./limbWorker.js', import.meta.url), { type: 'module' });
  let waiting = null, seq = 0, ms = 0, dead = false; const model = await loadBinary(MODEL).catch((e) => { worker.terminate(); throw e; });
  await new Promise((res, rej) => {
    const timer = setTimeout(() => rej(new Error('timeout')), 60000);
    worker.onerror = (e) => { clearTimeout(timer); rej(new Error(e.message || 'worker failed')); };
    worker.onmessage = ({ data }) => { clearTimeout(timer); if (data.type === 'ready') res(); else rej(new Error(data.message)); };
    const copy = model.buffer.slice(model.byteOffset, model.byteOffset + model.byteLength); worker.postMessage({ type: 'init', model: copy }, [copy]);
  }).catch((e) => { worker.terminate(); throw e; });
  worker.onerror = () => { dead = true; waiting?.(null); waiting = null; };
  worker.onmessage = ({ data }) => { if (data.type === 'error') onStatus?.(`part model: ${data.message}`); const w = waiting; waiting = null; w?.(data.type === 'result' ? data : null); };
  const canvas = document.createElement('canvas'); const g = canvas.getContext('2d', { alpha: false, willReadFrequently: true });

  /**
   * @param src canvas / video with the frame (W × H px)
   * @param region {x, y, w, h} in frame px (default: everything); may reach beyond the frame
   * @param mirror look at the mirrored picture (results are mirrored back): a second opinion
   */
  async function detect(src, W, H, region = null, mirror = false) {
    if (waiting || dead) return null;
    const r = region ?? { x: 0, y: 0, w: W, h: H }; const a = r.w / r.h;
    const [w, h] = SIZES.reduce((b, s) => (Math.abs(Math.log(s[0] / s[1] / a)) < Math.abs(Math.log(b[0] / b[1] / a)) ? s : b));
    const k = Math.min(w / r.w, h / r.h), dx = (w - r.w * k) / 2, dy = (h - r.h * k) / 2;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    g.fillStyle = '#727272'; g.setTransform(1, 0, 0, 1, 0, 0); g.fillRect(0, 0, w, h); if (mirror) g.setTransform(-1, 0, 0, 1, w, 0); g.drawImage(src, 0, 0, W, H, dx - r.x * k, dy - r.y * k, W * k, H * k);
    const pixels = g.getImageData(0, 0, w, h).data.buffer; const id = ++seq;
    const res = await new Promise((ok) => { waiting = ok; worker.postMessage({ type: 'run', id, w, h, pixels }, [pixels]); });
    if (!res) return null; ms = ms ? ms + (res.ms - ms) * 0.2 : res.ms;
    const X = (x) => ((mirror ? w - x * CELL : x * CELL) - dx) / k + r.x, Y = (y) => (y * CELL - dy) / k + r.y;
    for (const L of res.limbs) { for (const p of Object.values(L.pts)) { p.x = X(p.x); p.y = Y(p.y); } L.extent = L.extent * CELL / k; if (mirror) L.left = 1 - L.left; }
    const peaks = {}; for (const [n, ps] of Object.entries(res.peaks)) peaks[n] = ps.map((p) => ({ x: X(p.x) / W, y: Y(p.y) / H, s: p.s }));
    return { limbs: res.limbs, evidence: res.evidence, peaks, full: !region, region, ms: res.ms, at: performance.now() };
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
