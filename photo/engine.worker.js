// Ruwaid photo engine worker.
// The stitch planner is heavy (10-15 s of pure JS on a laptop, far more on a
// phone). Running it here keeps the page responsive: the UI can paint, the
// progress bar moves, and the main thread never blocks.
self.window = self;
const evalScript = async (url) => {
  const txt = await (await fetch(url)).text();
  (0, eval)(txt); // indirect eval, so the loader's globals land on self
};

self.document = {
  createElement(t) {
    if (t === 'canvas') return new OffscreenCanvas(1, 1);
    // mediapipe injects a <script> to load its wasm module factory. Workers
    // have no DOM, so fetch and evaluate it at global scope instead.
    if (t === 'script') {
      const el = { _src: '', _load: [], _err: [], crossOrigin: '' };
      Object.defineProperty(el, 'src', { set(v) { el._src = v; }, get() { return el._src; } });
      el.addEventListener = (ev, f) => { (ev === 'error' ? el._err : el._load).push(f); };
      return el;
    }
    throw new Error('createElement:' + t);
  },
  body: {
    appendChild(el) {
      evalScript(el._src).then(() => el._load.forEach((f) => f()), (e) => el._err.forEach((f) => f(e)));
    },
  },
};

const post = (m) => self.postMessage(m);

// mediapipe accepts ImageData everywhere; turn worker canvases into that.
const asData = (src) => {
  if (typeof OffscreenCanvas !== 'undefined' && src instanceof OffscreenCanvas) {
    return src.getContext('2d').getImageData(0, 0, src.width, src.height);
  }
  return src;
};

let booted = null;
function boot(root) {
  if (!booted) booted = (async () => {
    const v = await import(/* @vite-ignore */ root + 'vision_bundle.mjs');
    const f = await v.FilesetResolver.forVisionTasks(root + 'wasm');
    const FL = await v.FaceLandmarker.createFromOptions(f, {
      baseOptions: { modelAssetPath: root + 'models/face_landmarker.task' },
      runningMode: 'IMAGE',
      numFaces: 8,
    });
    const SG = await v.ImageSegmenter.createFromOptions(f, {
      baseOptions: { modelAssetPath: root + 'models/selfie_multiclass_256x256.tflite' },
      runningMode: 'IMAGE',
      outputCategoryMask: true,
    });
    const wrap = (o, m) => { const orig = o[m].bind(o); o[m] = (s) => orig(asData(s)); return o; };
    self.window.FL = wrap(FL, 'detect');
    self.window.SG = wrap(SG, 'segment');
    self.window.FaceLandmarker = v.FaceLandmarker;
    return true;
  })();
  return booted;
}

self.onmessage = async (ev) => {
  const { bitmap, preset, opt, root, warmup } = ev.data || {};
  if (warmup) { try { await boot(root); post({ type: 'phase', phase: 'warmed' }); } catch (e) {} return; }
  try {
    post({ type: 'phase', phase: 'boot' });
    await boot(root);
    post({ type: 'phase', phase: 'plan' });
    const engine = await import(/* @vite-ignore */ root + 'engine.js');
    const r = await engine.run(bitmap, (engine.PRESETS && engine.PRESETS[preset]) || engine.PRESETS.balanced, opt);
    post({ type: 'phase', phase: 'order' });
    const { order } = await import(/* @vite-ignore */ root + 'order.js');
    const seq = order(r);
    post({ type: 'phase', phase: 'render' });
    const blob = await r.panels.final.convertToBlob({ type: 'image/png' });
    post({ type: 'done', rs: r.rs, Wc: r.Wc, H: r.H, stats: r.stats, seq, count: seq.length, blob });
  } catch (e) {
    post({ type: 'error', message: String((e && e.stack) || e) });
  }
};
