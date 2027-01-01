/* A phone filming a television sees the match small and tilted inside a room, and the pitch is then often calibrated wrongly (stage0/tv_test_results.txt).
   The user marks the four corners of the screen once; from then on every picture is straightened to a flat 16:9 frame before anything looks at it. */
(function (root) {
  const solve = (A, b) => { const n = b.length; for (let c = 0; c < n; c++) { let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r; [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
    if (Math.abs(A[c][c]) < 1e-9) return null; for (let r = c + 1; r < n; r++) { const f = A[r][c] / A[c][c]; for (let k = c; k < n; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; } }
    const x = Array(n).fill(0); for (let r = n - 1; r >= 0; r--) { let s = b[r]; for (let k = r + 1; k < n; k++) s -= A[r][k] * x[k]; x[r] = s / A[r][r]; } return x; };
  const homography = (from, to) => { const A = [], b = []; from.forEach(([x, y], i) => { const [u, v] = to[i]; A.push([x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(u, v); }); const h = solve(A, b); return h && [...h, 1]; };
  const apply = (h, x, y) => { const w = h[6] * x + h[7] * y + h[8]; return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w]; };
  /* four taps in any order -> top left, top right, bottom right, bottom left; null when they are not the corners of a usable screen */
  function order(pts) {
    if (!pts || pts.length !== 4) return null; const cx = pts.reduce((s, p) => s + p[0], 0) / 4, cy = pts.reduce((s, p) => s + p[1], 0) / 4;
    const a = pts.slice().sort((p, q) => Math.atan2(p[1] - cy, p[0] - cx) - Math.atan2(q[1] - cy, q[0] - cx));     // clockwise on a picture (y down)
    let k = 0; for (let i = 1; i < 4; i++) if (a[i][0] + a[i][1] < a[k][0] + a[k][1]) k = i;
    const q = [0, 1, 2, 3].map(i => a[(k + i) % 4]);
    for (let i = 0; i < 4; i++) { const o = q[i], u = q[(i + 1) % 4], v = q[(i + 2) % 4]; if ((u[0] - o[0]) * (v[1] - u[1]) - (u[1] - o[1]) * (v[0] - u[0]) <= 0) return null; }     // must be convex
    const len = i => Math.hypot(q[(i + 1) % 4][0] - q[i][0], q[(i + 1) % 4][1] - q[i][1]);
    return [0, 1, 2, 3].every(i => len(i) > 40) ? q : null;
  }
  const outSize = q => { const W = Math.round(Math.max(960, Math.min(1600, Math.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]), 1e9)) / 16) * 16; return [W, W * 9 / 16]; };
  /* source pixels (sw x sh) -> straight W x H picture; the lookup table is built once, then each frame is quick */
  function warper(quad, sw, sh, W, H) {
    const h = homography([[0, 0], [W, 0], [W, H], [0, H]], quad); if (!h) return null;
    const at = new Int32Array(W * H), fx = new Float32Array(W * H), fy = new Float32Array(W * H), out = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let [u, v] = apply(h, x + 0.5, y + 0.5); u = Math.max(0, Math.min(sw - 1.001, u - 0.5)); v = Math.max(0, Math.min(sh - 1.001, v - 0.5));
      const i = y * W + x; at[i] = (Math.floor(v) * sw + Math.floor(u)) * 4; fx[i] = u % 1; fy[i] = v % 1; }
    const row = sw * 4;
    return src => { for (let i = 0; i < W * H; i++) { const a = at[i], x = fx[i], y = fy[i], w0 = (1 - x) * (1 - y), w1 = x * (1 - y), w2 = (1 - x) * y, w3 = x * y, o = i * 4;
      for (let c = 0; c < 3; c++) out[o + c] = src[a + c] * w0 + src[a + 4 + c] * w1 + src[a + row + c] * w2 + src[a + row + 4 + c] * w3; out[o + 3] = 255; } return out; };
  }
  /* In the browser: draw(g, source, W, H) draws the source as it is, or its marked screen straightened. Corners are given in the source's own pixels. */
  function create() {
    let quad = null, warp = null, key = '', raw = null;
    const S = {
      get on() { return !!quad; },
      set(pts) { quad = pts ? order(pts) : null; warp = null; key = ''; return !!quad; },
      size() { return outSize(quad); },
      draw(g, src, W, H) {
        const sw = src.videoWidth || src.naturalWidth || src.width, sh = src.videoHeight || src.naturalHeight || src.height;
        if (!quad) return g.drawImage(src, 0, 0, W, H);
        const k = [sw, sh, W, H].join(); if (k !== key) { raw = document.createElement('canvas'); raw.width = sw; raw.height = sh; warp = warper(quad, sw, sh, W, H); key = k; }
        const r = raw.getContext('2d', { willReadFrequently: true }); r.drawImage(src, 0, 0, sw, sh);
        g.putImageData(new ImageData(warp(r.getImageData(0, 0, sw, sh).data), W, H), 0, 0);
      }
    };
    return S;
  }
  /* The next four taps on a canvas are the screen corners: they are marked on it and given to done() in canvas pixels. Returns a function that cancels. */
  function pick(cv, say, done) {
    const pts = [], names = ['ראשונה', 'שנייה', 'שלישית', 'רביעית'];
    const ask = () => say(`הקישו על פינות מסך הטלוויזיה (לא על המסגרת), בכל סדר: פינה ${names[pts.length]} מתוך 4.`);
    const tap = e => { e.stopImmediatePropagation(); e.preventDefault(); const r = cv.getBoundingClientRect(), p = [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]; pts.push(p);
      const g = cv.getContext('2d'); g.fillStyle = '#ff9800'; g.beginPath(); g.arc(p[0], p[1], cv.width / 150, 0, 7); g.fill();
      if (pts.length < 4) return ask(); cancel(); done(pts); };
    const cancel = () => cv.removeEventListener('pointerdown', tap, true);
    cv.addEventListener('pointerdown', tap, true); ask(); return cancel;
  }
  const api = { create, pick, order, warper, homography, apply, outSize };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.DSScreen = api;
})(this);
