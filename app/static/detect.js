/* Automatic person detection around a clicked point (snap to the feet): YOLOX-S (Apache-2.0, COCO, input 416x544) run with onnxruntime-web in the browser.
   The model (36 MB) and the runtime are fetched from the URLs below the first time it is used; the model is kept in the browser's database and the runtime in its cache; nothing about the image is sent anywhere (the model is downloaded, the inference runs locally).
   Override for offline use or tests: window.DS_DETECT_CONFIG = { ortBase, modelUrl } before this script. */
(function (root) {
  const CFG = Object.assign({ ortBase: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/', modelUrl: 'https://huggingface.co/cj-mills/yolox-coco-baseline-onnx/resolve/main/coco-yolox_s.onnx' }, root.DS_DETECT_CONFIG || {});
  // a second, larger model for still pictures: YOLOX-M, byte for byte the file of the authors' release 0.1.1rc0 (sha256 21ff6cfd...), Apache-2.0
  const ACCURATE = { url: 'https://huggingface.co/hr16/yolox-onnx/resolve/a124b32c3b7c5cebda1c7cd96178f0f9d2050125/yolox_m.onnx', tile: [640, 640] };
  const W = 416, H = 544, SCALE = 2;                         // the crop around the click is (W/SCALE x H/SCALE) = 208 x 272 source pixels, upscaled 2x (players in broadcast frames are small)
  let session = null, loading = null, grid = null;
  function loadScript(src) { return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('failed to load ' + src)); document.head.appendChild(s); }); }
  function makeGrid() {
    const gx = [], gy = [], st = [];
    for (const s of [8, 16, 32]) { const h = H / s, w = W / s; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { gx.push(x); gy.push(y); st.push(s); } }
    return { gx, gy, st, n: gx.length };
  }
  // the inference runtime, loaded once
  async function runtime(onStatus) {
    onStatus && onStatus('טוען את מנוע הזיהוי...');
    const gpu = !!(root.navigator && root.navigator.gpu) && !!CFG.preferGpu;
    if (!root.ort) await loadScript(CFG.ortBase + (gpu ? 'ort.webgpu.min.js' : 'ort.min.js'));
    root.ort.env.wasm.wasmPaths = CFG.ortBase; root.ort.env.wasm.numThreads = root.crossOriginIsolated ? Math.min(6, (root.navigator.hardwareConcurrency || 4)) : 1;     // several cores only when server.py sends the isolation headers
  }
  // the models are kept in the browser's database (it works for a page opened from a file too, where the ordinary cache does not hold them)
  const idb = (mode, work) => new Promise((res, rej) => { const o = root.indexedDB.open('ds-models', 1); o.onupgradeneeded = () => o.result.createObjectStore('m'); o.onerror = () => rej(o.error);
    o.onsuccess = () => { const tx = o.result.transaction('m', mode), q = work(tx.objectStore('m')); tx.oncomplete = () => { o.result.close(); res(q.result); }; tx.onerror = tx.onabort = () => { o.result.close(); rej(tx.error); }; }; });
  async function modelBytes(url) {
    try { const hit = await idb('readonly', st => st.get(url)); if (hit) return new Uint8Array(hit); } catch (e) { /* no database: download */ }
    const res = await root.fetch(url); if (!res.ok) throw new Error('failed to fetch the model: ' + res.status);
    const buf = await res.arrayBuffer();
    try { await idb('readwrite', st => st.put(buf, url)); } catch (e) { /* no room or not allowed: download again next time */ }
    return new Uint8Array(buf);
  }
  let accurate = null;
  async function loadAccurate(onStatus) {
    if (!accurate) accurate = (async () => {
      await runtime(onStatus); onStatus && onStatus('מוריד את מודל הזיהוי המדויק (101 MB, פעם אחת)...');
      const s = await root.ort.InferenceSession.create(await modelBytes(CFG.accurateUrl || ACCURATE.url), { executionProviders: ['wasm'] }); CFG.backend = 'wasm'; return s;
    })().catch(e => { accurate = null; throw e; });
    return accurate;
  }
  async function load(onStatus) {
    if (session) return session;
    if (!loading) loading = (async () => {
      const gpu = !!(root.navigator && root.navigator.gpu) && !!CFG.preferGpu;
      await runtime(onStatus);
      onStatus && onStatus('מוריד את מודל הזיהוי (36 MB, פעם אחת)...');
      if (CFG.worker && !gpu && /^https?:/.test(root.location ? root.location.protocol : '')) root.ort.env.wasm.proxy = true;     // not possible for a page opened from a file
      // a fresh copy per attempt: the runtime may take the buffer over (worker)
      const bytes = await modelBytes(CFG.modelUrl);
      try { session = await root.ort.InferenceSession.create(bytes.slice(), { executionProviders: gpu ? ['webgpu', 'wasm'] : ['wasm'] }); CFG.backend = gpu ? 'webgpu' : 'wasm'; }
      catch (e) { if (!gpu) throw e; session = await root.ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] }); CFG.backend = 'wasm'; }
      grid = makeGrid(); onStatus && onStatus('מודל הזיהוי מוכן'); return session;
    })().catch(e => { loading = null; throw e; });
    return loading;
  }
  // why something failed, in words a user can act on; the technical text is kept at the end for reports
  function why(e) {
    const text = String(e && e.message || e), name = String(e && e.name || '');
    const say = name === 'NotAllowedError' ? 'הגישה נדחתה. אשרו את הבקשה בדפדפן (או בהגדרות האתר) ונסו שוב.'
      : name === 'NotFoundError' ? 'לא נמצאה מצלמה במכשיר.'
      : name === 'NotReadableError' ? 'המצלמה תפוסה על ידי תוכנה אחרת. סגרו אותה ונסו שוב.'
      : /getDisplayMedia/.test(text) ? 'הדפדפן הזה לא יכול לשתף חלון (בטלפון זה לא אפשרי). השתמשו במצלמה או בקובץ.'
      : /getUserMedia|mediaDevices/.test(text) ? 'הדפדפן לא מאפשר מצלמה מהכתובת הזו. פתחו דרך localhost או https.'
      : /failed to load|fetch|network|NetworkError|Load failed/i.test(text) ? 'ההורדה של מנוע הזיהוי נכשלה: בדקו את החיבור לאינטרנט וחוסמי פרסומות. בקישור הפרטי של claude.ai ההורדה חסומה.'
      : /memory|allocat|OOM/i.test(text) ? 'אין מספיק זיכרון בדפדפן. סגרו לשוניות אחרות, רעננו, ונסו קטע קצר יותר.'
      : 'תקלה לא צפויה.';
    return `${say} (${text.slice(0, 100)})`;
  }
  // the ball detector trained for this project (ball_net.js holds it as text); the runtime comes with the person detector
  let ballSession = null;
  async function ballNet(onStatus) {
    if (ballSession) return ballSession;
    if (!root.DS_BALL_NET) return null;
    await runtime(onStatus);
    const bytes = Uint8Array.from(root.atob(root.DS_BALL_NET), c => c.charCodeAt(0));
    return (ballSession = await root.ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] }));
  }
  function iou(a, b) {
    const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]), inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9);
  }
  /* detect people in a crop of `img` (an <img> or canvas) centred on (cx, cy) in the image's own pixels. Returns boxes [x1, y1, x2, y2, score] in image pixels. */
  async function detectAround(img, cx, cy, onStatus, conf = 0.25) {
    const sess = await load(onStatus), cw = W / SCALE, ch = H / SCALE, x0 = Math.round(cx - cw / 2), y0 = Math.round(cy - ch / 2);
    const cv = document.createElement('canvas'); cv.width = W; cv.height = H; const c = cv.getContext('2d', { willReadFrequently: true });
    c.fillStyle = '#808080'; c.fillRect(0, 0, W, H); c.imageSmoothingQuality = 'high'; c.drawImage(img, x0, y0, cw, ch, 0, 0, W, H);   // areas outside the image stay grey
    const d = c.getImageData(0, 0, W, H).data, data = new Float32Array(3 * H * W), plane = H * W;
    for (let i = 0; i < plane; i++) { data[i] = d[i * 4 + 2]; data[plane + i] = d[i * 4 + 1]; data[2 * plane + i] = d[i * 4]; }           // BGR, 0-255 (the YOLOX convention)
    const out = (await sess.run({ input: new root.ort.Tensor('float32', data, [1, 3, H, W]) })).output.data, boxes = [];
    for (let i = 0; i < grid.n; i++) {
      const o = i * 85, s = out[o + 4] * out[o + 5]; if (s < conf) continue;                                                              // class 0 = person
      const x = (out[o] + grid.gx[i]) * grid.st[i], y = (out[o + 1] + grid.gy[i]) * grid.st[i], w = Math.exp(out[o + 2]) * grid.st[i], h = Math.exp(out[o + 3]) * grid.st[i];
      boxes.push([x - w / 2, y - h / 2, x + w / 2, y + h / 2, s]);
    }
    boxes.sort((a, b) => b[4] - a[4]); const keep = [];
    for (const b of boxes) if (keep.every(k => iou(k, b) < 0.5)) keep.push(b);
    return keep.map(b => [b[0] / SCALE + x0, b[1] / SCALE + y0, b[2] / SCALE + x0, b[3] / SCALE + y0, b[4]]);
  }
  /* the person under a click: the box that contains the point (the smallest, if several), else the nearest centre within 40 px. Foot point = bottom centre; a box wider than tall is a player on the ground: its centre is used and `lying` is set. */
  async function snapToFeet(img, px, py, onStatus) {
    const boxes = await detectAround(img, px, py, onStatus), inside = boxes.filter(b => px >= b[0] - 6 && px <= b[2] + 6 && py >= b[1] - 6 && py <= b[3] + 6);
    let b = inside.sort((u, v) => (u[2] - u[0]) * (u[3] - u[1]) - (v[2] - v[0]) * (v[3] - v[1]))[0];
    if (!b) { const near = boxes.map(t => [Math.hypot((t[0] + t[2]) / 2 - px, (t[1] + t[3]) / 2 - py), t]).filter(t => t[0] < 40).sort((u, v) => u[0] - v[0])[0]; b = near && near[1]; }
    if (!b) return null;
    const w = b[2] - b[0], h = b[3] - b[1], lying = w > 1.2 * h;
    return { foot: lying ? [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] : [(b[0] + b[2]) / 2, b[3]], box: b, lying, score: b[4] };
  }
  root.DSDetect = { snapToFeet, detectAround, load, loadAccurate, accurateTile: ACCURATE.tile, ballNet, why, config: CFG };
})(typeof window !== 'undefined' ? window : globalThis);
