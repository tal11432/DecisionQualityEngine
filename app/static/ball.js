/* Ball tracking from one tap (roadmap stage 3): a window that follows the ball, camera motion removed, candidates scored by look (the tapped patch), colour and movement,
   and several possible paths kept alive (beam search) so that a short occlusion or a wrong turn can be recovered from. Works in image pixels; no trained model. */
(function (root) {
  const CFG = { half: 5, search: 28, speedGain: 0.6, maxSearch: 90, beam: 24, perStep: 5, wLook: 1.2, wColour: 1.0, wMove: 1.0, wDist: 0.9, miss: 0.25, coast: 12, learn: 0.08, wNet: 1.0, netW: 1280 };
  // small grey copy for the camera motion
  function small(img, k) {
    const w = Math.floor(img.w / k), h = Math.floor(img.h / k), g = new Float32Array(w * h), d = img.data;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let s = 0, n = 0; for (let j = 0; j < k; j += 2) for (let i = 0; i < k; i += 2) { const p = 4 * ((y * k + j) * img.w + x * k + i); s += d[p] + d[p + 1] + d[p + 2]; n += 3; } g[y * w + x] = s / n; }
    return { g, w, h, k };
  }
  // shift (in image pixels) that maps the previous frame onto this one: the background dominates, so the best overall match is the camera
  function cameraShift(a, b, guess) {
    const cost = (dx, dy) => { let s = 0, n = 0; for (let y = 10; y < a.h - 10; y += 3) for (let x = 10; x < a.w - 10; x += 3) { const u = x + dx, v = y + dy; if (u < 0 || v < 0 || u >= b.w || v >= b.h) continue; s += Math.min(40, Math.abs(a.g[y * a.w + x] - b.g[v * b.w + u])); n++; } return n ? s / n : 1e9; };
    const gx = Math.round(guess[0] / a.k), gy = Math.round(guess[1] / a.k); let best = [gx, gy, cost(gx, gy)];
    for (const [r, st] of [[12, 3], [2, 1]]) { const [cx, cy] = best; for (let dy = cy - r; dy <= cy + r; dy += st) for (let dx = cx - r; dx <= cx + r; dx += st) { const c = cost(dx, dy); if (c < best[2]) best = [dx, dy, c]; } }
    const sub = (m, z, p) => { const d = m - 2 * z + p; return d > 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (m - p) / d)) : 0; };
    const [x, y, z] = best; return [(x + sub(cost(x - 1, y), z, cost(x + 1, y))) * a.k, (y + sub(cost(x, y - 1), z, cost(x, y + 1))) * a.k];
  }
  // how different two frames still are once the camera shift is removed: small while one shot goes on, large at a cut
  function change(a, b, shift) {
    const dx = Math.round(shift[0] / a.k), dy = Math.round(shift[1] / a.k); let s = 0, n = 0;
    for (let y = 2; y < a.h - 2; y += 2) for (let x = 2; x < a.w - 2; x += 2) { const u = x + dx, v = y + dy; if (u < 0 || v < 0 || u >= b.w || v >= b.h) continue; s += Math.abs(a.g[y * a.w + x] - b.g[v * b.w + u]); n++; }
    return n > 50 ? s / n : 255;
  }
  function patch(img, x, y, h) {
    const n = 2 * h + 1, out = new Float32Array(3 * n * n), d = img.data; let i = 0;
    for (let v = -h; v <= h; v++) for (let u = -h; u <= h; u++) { const p = 4 * (Math.max(0, Math.min(img.h - 1, y + v)) * img.w + Math.max(0, Math.min(img.w - 1, x + u))); out[i++] = d[p]; out[i++] = d[p + 1]; out[i++] = d[p + 2]; }
    return out;
  }
  const grey = p => { const n = p.length / 3, g = new Float32Array(n); let m = 0; for (let i = 0; i < n; i++) { g[i] = (p[3 * i] + p[3 * i + 1] + p[3 * i + 2]) / 3; m += g[i]; } m /= n; let s = 0; for (let i = 0; i < n; i++) { g[i] -= m; s += g[i] * g[i]; } s = Math.sqrt(s) + 1e-6; for (let i = 0; i < n; i++) g[i] /= s; return g; };
  const core = (p, h) => { const n = 2 * h + 1, c = [0, 0, 0]; let m = 0; for (let v = h - 2; v <= h + 2; v++) for (let u = h - 2; u <= h + 2; u++) { for (let k = 0; k < 3; k++) c[k] += p[3 * (v * n + u) + k]; m++; } return c.map(x => x / m); };
  const diffAt = (img, other, x, y, dx, dy) => { let s = 0, n = 0; for (let v = -2; v <= 2; v++) for (let u = -2; u <= 2; u++) { const ax = x + u, ay = y + v, bx = Math.round(ax + dx), by = Math.round(ay + dy); if (ax < 0 || ay < 0 || ax >= img.w || ay >= img.h || bx < 0 || by < 0 || bx >= other.w || by >= other.h) continue; const p = 4 * (ay * img.w + ax), q = 4 * (by * other.w + bx); s += Math.abs(img.data[p] - other.data[q]) + Math.abs(img.data[p + 1] - other.data[q + 1]) + Math.abs(img.data[p + 2] - other.data[q + 2]); n += 3; } return n ? s / n : 0; };

  /* The optional trained ball detector (ball_net.onnx). Input: the picture scaled to netW wide, three times over (it was trained to accept a still picture), sides cut to multiples of 8. */
  function netInput(img) {
    const W = CFG.netW, H = Math.floor(img.h * W / img.w / 8) * 8, sx = img.w / W, out = new Float32Array(9 * H * W), d = img.data;
    for (let y = 0; y < H; y++) { const fy = Math.max(0, Math.min(img.h - 1.001, (y + 0.5) * sx - 0.5)), y0 = fy | 0, wy = fy - y0;
      for (let x = 0; x < W; x++) { const fx = Math.max(0, Math.min(img.w - 1.001, (x + 0.5) * sx - 0.5)), x0 = fx | 0, wx = fx - x0, p = 4 * (y0 * img.w + x0), q = p + 4 * img.w;
        for (let c = 0; c < 3; c++) { const v = ((d[p + c] * (1 - wx) + d[p + 4 + c] * wx) * (1 - wy) + (d[q + c] * (1 - wx) + d[q + 4 + c] * wx) * wy) / 255 - 0.5, o = y * W + x; out[c * H * W + o] = v; out[(c + 3) * H * W + o] = v; out[(c + 6) * H * W + o] = v; } } }
    return { data: out, w: W, h: H };
  }
  // logits of the network (half the input size) -> probabilities with the size of one cell in image pixels
  function heatMap(logits, input, img) { const w = input.w / 2, h = input.h / 2, p = new Float32Array(w * h); for (let i = 0; i < p.length; i++) p[i] = 1 / (1 + Math.exp(-logits[i])); return { p, w, h, k: 2 * img.w / input.w }; }
  const heatAt = (heat, x, y) => { const u = Math.floor(x / heat.k), v = Math.floor(y / heat.k); let m = 0; for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) { const a = u + i, b = v + j; if (a >= 0 && b >= 0 && a < heat.w && b < heat.h) m = Math.max(m, heat.p[b * heat.w + a]); } return m; };
  function heatPeaks(heat, cx, cy, radius) {
    const out = [], k = heat.k;
    for (let v = Math.max(1, Math.floor((cy - radius) / k)); v <= Math.min(heat.h - 2, Math.ceil((cy + radius) / k)); v++) for (let u = Math.max(1, Math.floor((cx - radius) / k)); u <= Math.min(heat.w - 2, Math.ceil((cx + radius) / k)); u++) {
      const i = v * heat.w + u, m = heat.p[i]; if (m < 0.2 || m < heat.p[i - 1] || m < heat.p[i + 1] || m < heat.p[i - heat.w] || m < heat.p[i + heat.w]) continue;
      out.push([Math.round((u + 0.5) * k), Math.round((v + 0.5) * k), m]); }
    return out.sort((a, b) => b[2] - a[2]).slice(0, 4);
  }

  /* Candidates around a predicted point: every other pixel of the window gets a cheap colour test, the best ones the full score. */
  function candidates(T, cur, prev, shift, cx, cy, radius, heat) {
    const h = CFG.half, rough = [];
    for (let y = Math.round(cy - radius); y <= cy + radius; y += 2) for (let x = Math.round(cx - radius); x <= cx + radius; x += 2) {
      if (x < h || y < h || x >= cur.w - h || y >= cur.h - h) continue; const p = 4 * (y * cur.w + x), d = cur.data, e = Math.hypot(d[p] - T.colour[0], d[p + 1] - T.colour[1], d[p + 2] - T.colour[2]);
      rough.push([e, x, y]); }
    rough.sort((a, b) => a[0] - b[0]); const out = [], tried = rough.slice(0, 220);
    if (heat) for (const [x, y] of heatPeaks(heat, cx, cy, radius)) if (x >= h && y >= h && x < cur.w - h && y < cur.h - h) tried.push([0, x, y]);
    for (const [, x, y] of tried) {
      const q = patch(cur, x, y, h), g = grey(q); let look = 0; for (let i = 0; i < g.length; i++) look += g[i] * T.grey[i];
      const c = core(q, h), colour = 1 - Math.min(1, Math.hypot(c[0] - T.colour[0], c[1] - T.colour[1], c[2] - T.colour[2]) / 110);
      const move = prev ? Math.min(1, diffAt(cur, prev, x, y, -shift[0], -shift[1]) / 35) : 0;
      const net = heat ? heatAt(heat, x, y) : 0;
      out.push({ x, y, look, colour, s: CFG.wLook * look + CFG.wColour * colour + CFG.wMove * move + CFG.wNet * net }); }
    out.sort((a, b) => b.s - a.s); const keep = [];
    for (const c of out) { if (keep.every(k => Math.hypot(k.x - c.x, k.y - c.y) > 7)) keep.push(c); if (keep.length >= CFG.perStep) break; }
    return keep;
  }

  function create(img, x, y) {
    const q = patch(img, Math.round(x), Math.round(y), CFG.half), T = { grey: grey(q), colour: core(q, CFG.half) };
    const first = { x, y, vx: 0, vy: 0, total: 0, lost: 0, quality: 1, back: null };
    let beam = [first], prev = img, prevSmall = small(img, 8), shift = [0, 0]; const shifts = [[0, 0]], steps = [beam];
    return {
      step(cur, heat) {
        const s = small(cur, 8); shift = cameraShift(prevSmall, s, shift); shifts.push(shift);
        const next = [];
        for (const b of beam) {
          const speed = Math.hypot(b.vx, b.vy), px = b.x + shift[0] + b.vx, py = b.y + shift[1] + b.vy, radius = Math.min(CFG.maxSearch, CFG.search + CFG.speedGain * speed + 6 * b.lost);
          for (const c of candidates(T, cur, prev, shift, px, py, radius, heat)) {
            const far = Math.hypot(c.x - px, c.y - py) / radius, vx = c.x - b.x - shift[0], vy = c.y - b.y - shift[1], a = b.lost ? 1 / (b.lost + 1) : 0.6;
            next.push({ x: c.x, y: c.y, vx: b.vx * (1 - a) + vx * a, vy: b.vy * (1 - a) + vy * a, total: 0.92 * b.total + c.s - CFG.wDist * far, lost: 0, quality: (c.look + c.colour) / 2, back: b });
          }
          // hidden: carry on along the predicted path
          if (b.lost < CFG.coast) next.push({ x: px, y: py, vx: b.vx * 0.9, vy: b.vy * 0.9, total: 0.92 * b.total + CFG.miss, lost: b.lost + 1, quality: 0, back: b });
        }
        next.sort((a, b) => b.total - a.total); beam = [];
        for (const h of next) { if (beam.every(k => Math.hypot(k.x - h.x, k.y - h.y) > 6 || Math.hypot(k.vx - h.vx, k.vy - h.vy) > 8)) beam.push(h); if (beam.length >= CFG.beam) break; }
        if (!beam.length) beam = [Object.assign({}, steps[steps.length - 1][0], { lost: CFG.coast, back: steps[steps.length - 1][0] })];
        const best = beam[0]; if (!best.lost && best.quality > 0.7) { const q = patch(cur, best.x, best.y, CFG.half), g = grey(q), c = core(q, CFG.half); for (let i = 0; i < g.length; i++) T.grey[i] += CFG.learn * (g[i] - T.grey[i]); for (let k = 0; k < 3; k++) T.colour[k] += CFG.learn * (c[k] - T.colour[k]); }
        steps.push(beam); prev = cur; prevSmall = s;
        return { x: best.x, y: best.y, lost: best.lost, quality: best.quality };
      },
      // the most likely path seen with hindsight: follow the best final hypothesis back
      path() { const out = []; for (let n = steps[steps.length - 1][0]; n; n = n.back) out.push({ x: n.x, y: n.y, lost: n.lost, quality: n.quality }); return out.reverse(); },
      shifts
    };
  }
  /* Finding the ball with no tap, when the whole clip is known (video page): the detector's peaks of every frame are joined into the chains that explain them best.
     A chain gains from strong peaks and pays for long jumps (camera movement removed) and for frames with no peak. Chosen on development clips (stage0/ball_test_results.txt). */
  const PATH = { bias: -1, jump: 2, free: 35, gap: 5, miss: 0.6, start: 1, keep: 12, min: 0.05 };
  function peaks(heat) {
    const out = [], w = heat.w, p = heat.p;
    for (let v = 1; v < heat.h - 1; v++) for (let u = 1; u < w - 1; u++) { const i = v * w + u, m = p[i]; if (m < PATH.min || m < p[i - 1] || m < p[i + 1] || m < p[i - w] || m < p[i + w]) continue; out.push([(u + 0.5) * heat.k, (v + 0.5) * heat.k, m]); }
    return out.sort((a, b) => b[2] - a[2]).slice(0, PATH.keep);
  }
  /* frames: [{ c: peaks, shift: camera shift from the previous frame }] -> per frame { x, y, p } or null (p = 0: bridged between two peaks) */
  function bestPath(frames) {
    const off = [], rows = []; let ox = 0, oy = 0;
    frames.forEach((f, t) => {
      ox += f.shift[0]; oy += f.shift[1]; off.push([ox, oy]);
      rows.push(f.c.map(([x, y, p]) => {
        const wx = x - ox, wy = y - oy; let best = -PATH.start, back = null;
        for (let g = 1; g <= Math.min(PATH.gap, t); g++) for (const n of rows[t - g]) { const d = Math.hypot(wx - n.wx, wy - n.wy), v = n.score - PATH.jump * Math.max(0, d - PATH.free * g) / 100 - PATH.miss * (g - 1) - 0.002 * Math.min(d, 60); if (v > best) { best = v; back = n; } }
        return { score: best + Math.log(Math.max(p, 1e-3) / (1 - Math.min(p, 0.999))) - PATH.bias, back, wx, wy, x, y, p, t };
      }));
    });
    const out = frames.map(() => null), used = new Set();
    for (const end of rows.flat().sort((a, b) => b.score - a.score)) {
      if (used.has(end.t)) continue; const chain = []; let n = end; for (; n && !used.has(n.t); n = n.back) chain.unshift(n);
      if (chain.length < 3 || end.score - (n ? n.score : 0) < 1) continue;
      let clash = false; for (let t = chain[0].t; t <= end.t; t++) if (used.has(t)) clash = true; if (clash) continue;
      for (let t = chain[0].t; t <= end.t; t++) used.add(t);
      chain.forEach((a, i) => { out[a.t] = { x: a.x, y: a.y, p: a.p }; const b = chain[i + 1]; if (b) for (let t = a.t + 1; t < b.t; t++) { const r = (t - a.t) / (b.t - a.t); out[t] = { x: a.wx + (b.wx - a.wx) * r + off[t][0], y: a.wy + (b.wy - a.wy) * r + off[t][1], p: 0 }; } });
    }
    return out;
  }
  const api = { create, cameraShift, change, small, netInput, heatMap, peaks, bestPath, CFG, PATH };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.DSBall = api;
})(typeof window !== 'undefined' ? window : globalThis);
