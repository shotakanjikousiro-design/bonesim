// Runs the part model (models/limbnet*.onnx) off the main thread, so the camera picture never waits for it.
//
// ONNX Runtime Web is kept at 1.18.0 on purpose. Later versions ship only a multi-threaded build,
// which asks for 4 GB of shared memory at the start even with one thread; iPhones refuse that
// ("RangeError: Out of memory") and the part model never starts. 1.18 still has a build with
// ordinary, growing memory.
import * as ort from '../../vendor/onnxruntime/ort.wasm.min.mjs';
import { decode } from './limbDecode.js';

ort.env.wasm.wasmPaths = new URL('../../vendor/onnxruntime/', import.meta.url).href;
ort.env.wasm.numThreads = 1; ort.env.wasm.simd = true; ort.env.wasm.proxy = false; // threads need cross-origin isolation, which GitHub Pages does not offer
let sessions = {}, buf = null; // limb: single arms and legs; person: hands and whole people (limbNet.js)

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'init') {
      for (const [who, model] of Object.entries(data.models)) sessions[who] = await ort.InferenceSession.create(model, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      self.postMessage({ type: 'ready' }); return;
    }
    const { id, w, h } = data; const px = new Uint8ClampedArray(data.pixels), n = w * h; const t0 = performance.now();
    if (!buf || buf.length !== 3 * n) buf = new Float32Array(3 * n);
    for (let i = 0, j = 0; i < n; i++, j += 4) { buf[i] = px[j]; buf[n + i] = px[j + 1]; buf[2 * n + i] = px[j + 2]; }
    const out = await sessions[data.who].run({ image: new ort.Tensor('float32', buf, [1, 3, h, w]) }); const m = out.maps;
    self.postMessage({ type: 'result', id, ms: performance.now() - t0, ...decode(m.data, m.dims[2], m.dims[3]) });
  } catch (e) { self.postMessage({ type: 'error', id: data.id, message: String(e?.message ?? e) }); }
};
