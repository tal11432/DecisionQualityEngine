/* Automatic pitch calibration from one broadcast frame (roadmap stage 1): grass mask -> thin bright "line" pixels -> Hough lines -> every plausible assignment of four lines to real pitch lines ->
   the homography whose projected pitch covers the line pixels best -> least-squares refinement. Pure JavaScript, no dependencies; works in the browser (window.DSPitch) and in node.
   World coordinates are metres in the ATTACKING frame: the visible goal is at X = 105, Y grows to the attacker's right (so the picture may show that goal on the left or on the right).
   Returns H (image pixels of the input -> metres), its inverse, and a confidence. Nothing here was fitted; thresholds were chosen on the development frames (data/pitchset/valid). */
(function (root) {
  // ---------------- pitch template (the half with the visible goal)
  const ACROSS = [105, 99.5, 88.5, 52.5], ALONG = [0, 13.84, 24.84, 43.16, 54.16, 68];
  const arc = (cx, cy, r, a0, a1, n) => { const p = []; for (let i = 0; i < n; i++) { const t = a0 + (a1 - a0) * i / n, u = a0 + (a1 - a0) * (i + 1) / n; p.push([[cx + r * Math.cos(t), cy + r * Math.sin(t)], [cx + r * Math.cos(u), cy + r * Math.sin(u)]]); } return p; };
  const HALF = Math.acos(5.5 / 9.15);
  const SEGS = [[[105, 0], [105, 68]], [[99.5, 24.84], [99.5, 43.16]], [[99.5, 24.84], [105, 24.84]], [[99.5, 43.16], [105, 43.16]],
    [[88.5, 13.84], [88.5, 54.16]], [[88.5, 13.84], [105, 13.84]], [[88.5, 54.16], [105, 54.16]], [[52.5, 0], [105, 0]], [[52.5, 68], [105, 68]], [[52.5, 0], [52.5, 68]]]
    .concat(arc(94, 34, 9.15, Math.PI - HALF, Math.PI + HALF, 8), arc(52.5, 34, 9.15, 0, 2 * Math.PI, 20));

  // ---------------- small linear algebra
  function solve(A, n) { for (let c = 0; c < n; c++) { let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r; if (Math.abs(A[p][c]) < 1e-12) return null; const t = A[c]; A[c] = A[p]; A[p] = t;
      for (let r = 0; r < n; r++) { if (r === c) continue; const f = A[r][c] / A[c][c]; if (f) for (let k = c; k <= n; k++) A[r][k] -= f * A[c][k]; } } return A.map((r, i) => r[n] / r[i]); }
  // homography world -> image, both scaled to order 1 for conditioning; exact for 4 pairs, least squares (weighted) for more
  function homography(W, I, weights) {
    const rows = []; for (let i = 0; i < W.length; i++) { const x = W[i][0] / 100, y = W[i][1] / 100, u = I[i][0] / 1000, v = I[i][1] / 1000, w = weights ? weights[i] : 1;
      rows.push([w * x, w * y, w, 0, 0, 0, -w * u * x, -w * u * y, w * u], [0, 0, 0, w * x, w * y, w, -w * v * x, -w * v * y, w * v]); }
    let A = rows; if (rows.length > 8) { A = []; for (let i = 0; i < 8; i++) { const r = new Array(9).fill(0); for (const q of rows) { const f = q[i]; if (f) for (let j = 0; j < 9; j++) r[j] += f * q[j]; } A.push(r); } } else A = rows.map(r => r.slice());
    const h = solve(A, 8); if (!h) return null;
    return [10 * h[0], 10 * h[1], 1000 * h[2], 10 * h[3], 10 * h[4], 1000 * h[5], h[6] / 100, h[7] / 100, 1];
  }
  const proj = (H, x, y) => { const w = H[6] * x + H[7] * y + H[8]; return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w, w]; };
  function inv3(m) { const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, det = a * A + b * B + c * C; if (Math.abs(det) < 1e-12) return null;
    return [A / det, (c * h - b * i) / det, (b * f - c * e) / det, B / det, (a * i - c * g) / det, (c * d - a * f) / det, C / det, (b * g - a * h) / det, (a * e - b * d) / det]; }

  // ---------------- image processing
  function masks(rgba, w, h) {
    const n = w * h, lum = new Float32Array(n), integ = new Int32Array((w + 1) * (h + 1));
    for (let y = 0; y < h; y++) { let row = 0; for (let x = 0; x < w; x++) { const i = y * w + x, r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2]; lum[i] = 0.3 * r + 0.59 * g + 0.11 * b;
        row += (g > r * 1.03 && g > b * 1.12 && g > 40) ? 1 : 0; integ[(y + 1) * (w + 1) + x + 1] = integ[y * (w + 1) + x + 1] + row; } }
    const frac = (x, y, k) => { const x0 = Math.max(0, x - k), x1 = Math.min(w, x + k + 1), y0 = Math.max(0, y - k), y1 = Math.min(h, y + k + 1);
      return (integ[y1 * (w + 1) + x1] - integ[y0 * (w + 1) + x1] - integ[y1 * (w + 1) + x0] + integ[y0 * (w + 1) + x0]) / ((x1 - x0) * (y1 - y0)); };
    const field = new Uint8Array(n), line = new Uint8Array(n), s = Math.max(3, Math.round(w / 220)), k = Math.round(w / 75);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; if (frac(x, y, k) < 0.55) continue; field[i] = 1;
      if (x < s || y < s || x >= w - s || y >= h - s) continue; const v = lum[i];
      const across = v - lum[i - s] > 14 && v - lum[i + s] > 14, down = v - lum[i - s * w] > 14 && v - lum[i + s * w] > 14;
      if (!(across || down)) continue; const r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2]; if (Math.min(r, g, b) < 0.42 * Math.max(r, g, b)) continue; line[i] = 1; }
    // thin bright VERTICAL strokes anywhere (goal posts stand against boards and crowd, outside the grass)
    const post = new Uint8Array(n); for (let y = 0; y < h; y++) for (let x = s; x < w - s; x++) { const i = y * w + x, v = lum[i]; if (v > 110 && v - lum[i - s] > 16 && v - lum[i + s] > 16) post[i] = 1; }
    // the pitch is the largest connected green region (stands, boards and screens can be green too); line pixels outside it are dropped
    const label = new Int32Array(n), stack = new Int32Array(n); let bestL = 0, bestN = 0, id = 0;
    for (let i = 0; i < n; i++) { if (!field[i] || label[i]) continue; id++; let sp = 0, count = 0; stack[sp++] = i; label[i] = id;
      while (sp) { const j = stack[--sp], x = j % w; count++; for (const m of [x > 0 ? j - 1 : -1, x < w - 1 ? j + 1 : -1, j - w, j + w]) if (m >= 0 && m < n && field[m] && !label[m]) { label[m] = id; stack[sp++] = m; } }
      if (count > bestN) { bestN = count; bestL = id; } }
    for (let i = 0; i < n; i++) if (label[i] !== bestL) { field[i] = 0; line[i] = 0; }
    return { field, line, post };
  }

  // Hough with greedy removal: strongest line, refit its pixels (principal axis), keep its longest connected run, remove, repeat
  function hough(line, w, h, maxLines) {
    let pts = []; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (line[y * w + x]) pts.push(x, y);
    const NT = 180, cs = [], sn = []; for (let t = 0; t < NT; t++) { cs.push(Math.cos(t * Math.PI / NT)); sn.push(Math.sin(t * Math.PI / NT)); }
    const diag = Math.hypot(w, h), dr = 2, NR = Math.ceil(2 * diag / dr) + 1, out = [];
    for (let it = 0; it < maxLines + 12 && out.length < maxLines && pts.length > 60; it++) {
      const acc = new Int32Array(NT * NR);
      for (let i = 0; i < pts.length; i += 2) for (let t = 0; t < NT; t++) acc[t * NR + Math.round((pts[i] * cs[t] + pts[i + 1] * sn[t] + diag) / dr)]++;
      let best = 0; for (let j = 1; j < acc.length; j++) if (acc[j] > acc[best]) best = j; if (acc[best] < 30) break;
      let t = Math.floor(best / NR), c = cs[t], s = sn[t], rho = (best % NR) * dr - diag, cx = 0, cy = 0, m = 0, sxx = 0, sxy = 0, syy = 0;
      for (let pass = 0; pass < 2; pass++) { cx = cy = m = sxx = sxy = syy = 0; for (let i = 0; i < pts.length; i += 2) if (Math.abs(pts[i] * c + pts[i + 1] * s - rho) < 3) { const x = pts[i], y = pts[i + 1]; m++; cx += x; cy += y; sxx += x * x; sxy += x * y; syy += y * y; }
        if (m < 10) break; cx /= m; cy /= m; sxx = sxx / m - cx * cx; sxy = sxy / m - cx * cy; syy = syy / m - cy * cy; const th = 0.5 * Math.atan2(2 * sxy, sxx - syy); c = -Math.sin(th); s = Math.cos(th); rho = cx * c + cy * s; }
      const along = [], rest = []; for (let i = 0; i < pts.length; i += 2) if (Math.abs(pts[i] * c + pts[i + 1] * s - rho) < 3.5) along.push(-pts[i] * s + pts[i + 1] * c); else rest.push(pts[i], pts[i + 1]);
      pts = rest; along.sort((a, b) => a - b); let len = 0, from = 0, a0 = 0, a1 = 0;
      for (let i = 1; i <= along.length; i++) if (i === along.length || along[i] - along[i - 1] > 22) { const l = along[i - 1] - along[from]; if (l > len) { len = l; a0 = along[from]; a1 = along[i - 1]; } from = i; }
      let support = 0; for (const a of along) if (a >= a0 && a <= a1) support++;
      if (len >= 40 && support >= 30 && support / len > 0.4) out.push({ a: c, b: s, c: -rho, len, support, mx: -s * (a0 + a1) / 2 + c * rho, my: c * (a0 + a1) / 2 + s * rho });
    }
    return out;
  }
  const cross = (p, q) => { const d = p.a * q.b - q.a * p.b; return Math.abs(d) < 1e-9 ? null : [(p.b * q.c - q.b * p.c) / d, (q.a * p.c - p.a * q.c) / d]; };

  // ---------------- scoring a homography against the line pixels
  function dilate(line, w, h, r) { const out = new Uint8Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (line[y * w + x]) for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) { const u = x + dx, v = y + dy; if (u >= 0 && v >= 0 && u < w && v < h) out[v * w + u] = 1; } return out; }
  let stamp = null, round = 0;
  // pixels per metre (largest and smallest) of the mapping at a world point: rejects pitches squashed onto a single line
  function stretch(H, x, y) { const p = proj(H, x, y), a = (H[0] - H[6] * p[0]) / p[2], b = (H[1] - H[7] * p[0]) / p[2], c = (H[3] - H[6] * p[1]) / p[2], d = (H[4] - H[7] * p[1]) / p[2], q = a * a + b * b + c * c + d * d, det = Math.abs(a * d - b * c), smax = Math.sqrt((q + Math.sqrt(Math.max(0, q * q - 4 * det * det))) / 2); return [smax, det / smax, p[2]]; }
  function plausibleAt(H, x, y) { const [hi, lo, z] = stretch(H, x, y); return z > 0.02 && lo > 1.2 && hi < 120 && hi / lo < 14; }
  const plausible = H => plausibleAt(H, 97, 34);
  function score(H, near, field, w, h, step, collect) {
    let hit = 0, miss = 0; if (!stamp || stamp.length < w * h) stamp = new Int32Array(w * h); round++;
    for (const sg of SEGS) {
      const p = proj(H, sg[0][0], sg[0][1]), q = proj(H, sg[1][0], sg[1][1]); if (p[2] <= 0 && q[2] <= 0) continue;
      let t0 = 0, t1 = 1; if (p[2] <= 0.05 || q[2] <= 0.05) { const t = (0.05 - p[2]) / (q[2] - p[2]); if (p[2] <= 0.05) t0 = t; else t1 = t; }
      const at = t => proj(H, sg[0][0] + (sg[1][0] - sg[0][0]) * t, sg[0][1] + (sg[1][1] - sg[0][1]) * t), A = at(t0), B = at(t1);
      const L = Math.hypot(B[0] - A[0], B[1] - A[1]); if (!(L < 1e5)) return { total: -1e9, hit: 0, miss: 0 }; const n = Math.max(1, Math.ceil(L / step));
      for (let i = 0; i < n; i++) { const f = (i + 0.5) / n, x = Math.round(A[0] + (B[0] - A[0]) * f), y = Math.round(A[1] + (B[1] - A[1]) * f); if (x < 0 || y < 0 || x >= w || y >= h || !field[y * w + x]) continue;
        const cell = (y >> 2) * w + (x >> 2); if (stamp[cell] !== round) { stamp[cell] = round; if (near[y * w + x]) hit += L / n; else miss += L / n; }                 // the same picture area is counted once
        if (collect) collect.push([sg, t0 + (t1 - t0) * f, x, y, B[0] - A[0], B[1] - A[1]]); }
    }
    return { total: hit - 0.7 * miss, hit, miss };
  }

  // share of the line pixels that lie within 3 pixels of a line of the fitted pitch
  function share(H, line, near, field, w, h) {
    const col = [], used = new Set(); let total = 0; for (let i = 0; i < line.length; i++) total += line[i];
    score(H, near, field, w, h, 2, col);
    for (const [, , x, y] of col) for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) { const u = x + dx, v = y + dy; if (u >= 0 && v >= 0 && u < w && v < h && line[v * w + u]) used.add(v * w + u); }
    return used.size / Math.max(1, total);
  }

  function search(lines, near, field, w, h) {
    const inside = p => p && p[0] >= 0 && p[1] >= 0 && p[0] < w && p[1] < h && field[Math.round(p[1]) * w + Math.round(p[0])];
    const N = lines.length, parallelish = [];                                  // two lines of one family cannot cross inside the visible grass
    for (let i = 0; i < N; i++) { parallelish.push([]); for (let j = 0; j < N; j++) parallelish[i].push(!inside(cross(lines[i], lines[j]))); }
    const X = []; for (const a of ACROSS) for (const b of ACROSS) if (a !== b) X.push([a, b]); const Y = []; for (const a of ALONG) for (const b of ALONG) if (a !== b) Y.push([a, b]);
    const top = []; let floor = 0;
    for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) { if (!parallelish[i][j]) continue;
      for (let k = 0; k < N; k++) for (let l = k + 1; l < N; l++) { if (k === i || k === j || l === i || l === j || !parallelish[k][l]) continue;
        const P = [cross(lines[i], lines[k]), cross(lines[i], lines[l]), cross(lines[j], lines[l]), cross(lines[j], lines[k])];
        if (P.some(p => !p || Math.abs(p[0]) > 6 * w || Math.abs(p[1]) > 6 * w)) continue;
        let turns = 0, area = 0; for (let m = 0; m < 4; m++) { const a = P[m], b = P[(m + 1) % 4], c = P[(m + 2) % 4], z = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]); turns += z > 0 ? 1 : -1; area += a[0] * b[1] - b[0] * a[1]; }
        if (Math.abs(turns) !== 4 || Math.abs(area) < 2 * 900) continue;
        for (const [a1, a2] of X) for (const [b1, b2] of Y) {
          if (((a2 - a1) * (b2 - b1) > 0) !== (area < 0)) continue;             // the camera is above the ground: the picture is never a mirror image of the pitch
          const H = homography([[a1, b1], [a1, b2], [a2, b2], [a2, b1]], P); if (!H) continue;
          const ws = [H[6] * a1 + H[7] * b1 + 1, H[6] * a1 + H[7] * b2 + 1, H[6] * a2 + H[7] * b2 + 1, H[6] * a2 + H[7] * b1 + 1]; if (ws.some(v => v <= 0.02) || !plausible(H)) continue;
          const rough = score(H, near, field, w, h, 24); if (rough.total <= floor) continue;
          top.push({ H, s: rough.total });
          if (top.length > 400) { top.sort((a, b) => b.s - a.s); top.length = 150; floor = top[149].s; }
        }
      }
    }
    top.sort((a, b) => b.s - a.s); return top.slice(0, 150);
  }

  /* evidence for the goal: how much of each expected post (standing on the goal line at Y = 30.34 and 37.66, 2.44 m high) is actually a bright vertical stroke; 0..1, or null if neither base is in view */
  function goalPosts(H, post, w, h) {
    let sum = 0, n = 0;
    for (const y of [30.34, 37.66]) { const b = proj(H, 105, y); if (b[2] <= 0 || b[0] < 6 || b[0] >= w - 6 || b[1] < 20 || b[1] >= h + 10) continue;
      const height = Math.min(b[1], 2.44 * stretch(H, 105, y)[0] * 0.8); if (height < 14) continue; let best = 0;
      for (let dx = -8; dx <= 8; dx++) for (const lean of [-0.06, 0, 0.06]) { let on = 0, all = 0; for (let t = 4; t < height; t += 2) { const u = Math.round(b[0] + dx + lean * t), v = Math.round(b[1] - t); if (u < 0 || u >= w || v < 0 || v >= h) continue; all++; if (post[v * w + u] || post[v * w + u - 1] || post[v * w + u + 1]) on++; } if (all > 6) best = Math.max(best, on / all); }
      sum += best; n++; }
    return n ? sum / n : null;
  }
  function refine(H, line, near, field, w, h) {
    for (const win of [10, 7, 5, 3, 3]) {
      const S = []; score(H, near, field, w, h, 6, S); const W = [], I = [], weights = [];
      for (const [sg, t, x, y, dx, dy] of S) { const len = Math.hypot(dx, dy); if (!len) continue; const nx = -dy / len, ny = dx / len;
        for (let d = 0; d <= win; d++) { let found = null; for (const sign of d ? [1, -1] : [1]) { const u = Math.round(x + sign * d * nx), v = Math.round(y + sign * d * ny); if (u >= 0 && v >= 0 && u < w && v < h && line[v * w + u]) { found = [u, v]; break; } }
          if (found) { // centre of the painted line: average of the line pixels along the normal around the hit
              let su = 0, sv = 0, m = 0; for (let e = -3; e <= 3; e++) { const u = Math.round(found[0] + e * nx), v = Math.round(found[1] + e * ny); if (u >= 0 && v >= 0 && u < w && v < h && line[v * w + u]) { su += u; sv += v; m++; } }
              W.push([sg[0][0] + (sg[1][0] - sg[0][0]) * t, sg[0][1] + (sg[1][1] - sg[0][1]) * t]); I.push([su / m, sv / m]); weights.push(1 / (1 + d / 3)); break; } } }
      if (W.length < 12) break; const H2 = homography(W, I, weights); if (!H2) break;
      if (score(H2, near, field, w, h, 8).total < 0.8 * score(H, near, field, w, h, 8).total) break; H = H2;
    }
    return H;
  }

  /* ---------------- the view of the centre circle, where there is no penalty area to hold on to: the circle is found as an ellipse, and together with the halfway line
     and a touchline it fixes the mapping. The attack is taken to go to the right of the picture (no goal is in view). */
  function conicThrough(pts) {     // least squares a x2 + b xy + c y2 + d x + e y + f = 0 with a + c = 1, on centred and scaled points; returned as a symmetric 3x3 in pixels
    let mx = 0, my = 0; for (const p of pts) { mx += p[0]; my += p[1]; } mx /= pts.length; my /= pts.length; const k = 200;
    const A = []; for (let i = 0; i < 5; i++) A.push(new Array(6).fill(0));
    for (const p of pts) { const x = (p[0] - mx) / k, y = (p[1] - my) / k, r = [x * x - y * y, x * y, x, y, 1], v = -y * y; for (let i = 0; i < 5; i++) { for (let j = 0; j < 5; j++) A[i][j] += r[i] * r[j]; A[i][5] += r[i] * v; } }
    const s = solve(A, 5); if (!s) return null; const [a, b, d, e, f] = s, c = 1 - a; if (b * b - 4 * a * c >= 0) return null;
    const Q = [a / k / k, b / 2 / k / k, d / 2 / k, b / 2 / k / k, c / k / k, e / 2 / k, d / 2 / k, e / 2 / k, f];
    // back to pixel coordinates: Q' = T^t Q T with T the shift by (-mx, -my)
    const q02 = Q[2] - Q[0] * mx - Q[1] * my, q12 = Q[5] - Q[3] * mx - Q[4] * my, q22 = Q[8] - 2 * (Q[2] * mx + Q[5] * my) + Q[0] * mx * mx + 2 * Q[1] * mx * my + Q[4] * my * my;
    return [Q[0], Q[1], q02, Q[3], Q[4], q12, q02, q12, q22];
  }
  const polar = (Q, p) => [Q[0] * p[0] + Q[1] * p[1] + Q[2] * p[2], Q[3] * p[0] + Q[4] * p[1] + Q[5] * p[2], Q[6] * p[0] + Q[7] * p[1] + Q[8] * p[2]];
  const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  // distance of a pixel from the conic (first-order)
  const offConic = (Q, x, y) => { const l = polar(Q, [x, y, 1]); return Math.abs(l[0] * x + l[1] * y + l[2]) / (2 * Math.hypot(l[0], l[1]) + 1e-12); };
  function conicCut(Q, line) {     // the two points of the line [a, b, c] on the conic
    const [a, b, c] = line, n2 = a * a + b * b, o = [-a * c / n2, -b * c / n2, 1], d = [-b / Math.sqrt(n2), a / Math.sqrt(n2), 0], qd = polar(Q, d), qo = polar(Q, o);
    const A = d[0] * qd[0] + d[1] * qd[1], B = d[0] * qo[0] + d[1] * qo[1], C = o[0] * qo[0] + o[1] * qo[1] + qo[2], D = B * B - A * C; if (D <= 0 || !A) return null;
    return [(-B - Math.sqrt(D)) / A, (-B + Math.sqrt(D)) / A].map(t => [o[0] + t * d[0], o[1] + t * d[1]]);
  }
  function ellipses(line, w, h, lines) {
    const long = lines.filter(l => l.len > 0.3 * w), rest = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (line[y * w + x] && !long.some(l => Math.abs(l.a * x + l.b * y + l.c) < 4)) rest[y * w + x] = 1;
    // connected pieces (with a gap of a couple of pixels): the circle comes apart where lines and players cross it
    const grown = dilate(rest, w, h, 2), seen = new Uint8Array(w * h), comps = [], all = [];
    for (let i = 0; i < w * h; i++) { if (!grown[i] || seen[i]) continue; const stack = [i], pts = []; seen[i] = 1; let x0 = w, x1 = 0, y0 = h, y1 = 0;
      while (stack.length) { const j = stack.pop(), x = j % w, y = (j - x) / w; if (rest[j]) { pts.push([x, y]); if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
        for (const m of [x > 0 ? j - 1 : -1, x < w - 1 ? j + 1 : -1, j - w, j + w]) if (m >= 0 && m < w * h && grown[m] && !seen[m]) { seen[m] = 1; stack.push(m); } }
      if (pts.length >= 30 && Math.hypot(x1 - x0, y1 - y0) >= 45) comps.push(pts); }
    comps.sort((a, b) => b.length - a.length); comps.length = Math.min(comps.length, 10); for (const c of comps) for (let i = 0; i < c.length; i += 2) all.push(c[i]);
    const out = [], tryFit = set => {
      let Q = conicThrough(set.flat()); if (!Q) return; let inl;
      for (let pass = 0; pass < 2; pass++) { inl = all.filter(p => offConic(Q, p[0], p[1]) < (pass ? 2.5 : 5)); if (inl.length < 40) return; const Q2 = conicThrough(inl); if (!Q2) return; Q = Q2; }
      inl = all.filter(p => offConic(Q, p[0], p[1]) < 2.5); let cx = 0, cy = 0; const D = Q[0] * Q[4] - Q[1] * Q[1]; cx = (Q[1] * Q[5] - Q[4] * Q[2]) / D; cy = (Q[1] * Q[2] - Q[0] * Q[5]) / D;
      const wide = conicCut(Q, [0, 1, -cy]), tall = conicCut(Q, [1, 0, -cx]); if (!wide || !tall) return; const rx = Math.abs(wide[1][0] - wide[0][0]) / 2, ry = Math.abs(tall[1][1] - tall[0][1]) / 2;
      if (rx < 0.12 * w || rx > 1.2 * w || ry < 25 || rx < 1.3 * ry) return;     // the centre circle seen from the side: large and flat
      const bins = new Set(); for (const p of inl) bins.add(Math.floor((Math.atan2((p[1] - cy) / ry, (p[0] - cx) / rx) + Math.PI) / (2 * Math.PI) * 36) % 36);
      if (bins.size >= 16) out.push({ Q, cx, cy, value: bins.size * Math.sqrt(inl.length) });
    };
    for (let i = 0; i < comps.length; i++) { tryFit([comps[i]]); for (let j = i + 1; j < comps.length; j++) { tryFit([comps[i], comps[j]]); for (let k = j + 1; k < Math.min(comps.length, 7); k++) tryFit([comps[i], comps[j], comps[k]]); } }
    out.sort((a, b) => b.value - a.value); const kept = []; for (const e of out) if (kept.length < 3 && !kept.some(k => Math.hypot(k.cx - e.cx, k.cy - e.cy) < 20)) kept.push(e);
    return kept;
  }
  function centreCandidates(line, near, field, w, h, lines) {
    const out = [];
    for (const { Q, cx, cy } of ellipses(line, w, h, lines)) {
      for (const half of lines) {
        if (Math.abs(half.a * cx + half.b * cy + half.c) > 14 || Math.abs(half.b) > 0.85 * Math.abs(half.a)) continue;     // through the middle of the circle, and steep
        const cut = conicCut(Q, [half.a, half.b, half.c]); if (!cut) continue; const [F, N] = cut[0][1] < cut[1][1] ? cut : [cut[1], cut[0]];
        const Vx = cross3(polar(Q, [F[0], F[1], 1]), polar(Q, [N[0], N[1], 1]));     // tangents where the halfway line meets the circle run parallel to the touchlines
        const dir = [N[0] - F[0], N[1] - F[1]], len = Math.hypot(dir[0], dir[1]), u = [dir[0] / len, dir[1] / len], at = p => (p[0] - F[0]) * u[0] + (p[1] - F[1]) * u[1];
        for (const touch of lines) {
          if (touch === half) continue; const P = cross(half, touch); if (!P) continue; const sP = at(P);
          // either touchline will do: well beyond the far side of the circle (y = 0) or well in front of the near side (y = 68)
          const yT = sP < -0.3 * len ? 0 : sP > 1.3 * len ? 68 : null; if (yT === null) continue;
          if (Math.abs(touch.a) > 0.6) continue;     // roughly level in the picture
          // along the halfway line, world y -> picture is projective: fixed by y = 0, 24.85, 43.15
          const ys = [yT, 24.85, 43.15], ss = [sP, 0, len], M = ys.map((y, i) => [y, 1, -y * ss[i], ss[i]]); const m = solve(M.map(r => r.slice()), 3); if (!m) continue;
          const s34 = (m[0] * 34 + m[1]) / (m[2] * 34 + 1), C = [F[0] + u[0] * s34, F[1] + u[1] * s34, 1];
          const mid = cross3(C, Vx), ends = conicCut(Q, mid); if (!ends) continue; const [L, R] = ends[0][0] < ends[1][0] ? ends : [ends[1], ends[0]];
          const W = [[52.5, yT], [52.5, 24.85], [52.5, 43.15], [43.35, 34], [61.65, 34]], I = [P, F, N, L, R], H = homography(W, I); if (!H || !plausibleAt(H, 52.5, 34)) continue;
          if (I.some((p, i) => { const q = proj(H, W[i][0], W[i][1]); return q[2] <= 0 || Math.hypot(q[0] - p[0], q[1] - p[1]) > 25; })) continue;
          out.push({ H, s: score(H, near, field, w, h, 12).total });
        }
      }
    }
    out.sort((a, b) => b.s - a.s); return out.slice(0, 6);
  }
  /* A check that does not look at the pitch lines at all: a ground mapping implies a camera (square pixels, principal point in the middle of the picture),
     and that camera says how tall a standing person must look wherever their feet are. toImage: pitch -> picture; boxes: [x, y, w, h] of the people found.
     Returns null when there are too few upright people to tell, else { ok, ratio (seen / expected height), spread (upper / lower quartile of it) }. */
  function bodies(toImage, boxes, cx, cy) {
    const up = (boxes || []).filter(b => b[3] > 1.2 * b[2]); if (up.length < 5) return null;
    const m = []; for (let c = 0; c < 3; c++) m.push([toImage[c] - cx * toImage[6 + c], toImage[3 + c] - cy * toImage[6 + c], toImage[6 + c]]);
    const [c1, c2, c3] = m, e = [[c1[0] * c2[0] + c1[1] * c2[1], c1[2] * c2[2]], [c1[0] ** 2 + c1[1] ** 2 - c2[0] ** 2 - c2[1] ** 2, c1[2] ** 2 - c2[2] ** 2]];
    let num = 0, den = 0; for (const [a, b] of e) { const n = a * a + b * b || 1; num += a * b / n; den += a * a / n; }     // r1.r2 = 0 and |r1| = |r2|, for x = 1 / f^2
    const x = -num / den; if (!(x > 0)) return { ok: false, ratio: null, spread: null };
    const f = 1 / Math.sqrt(x), dir = v => [v[0] / f, v[1] / f, v[2]]; let r1 = dir(c1), r2 = dir(c2), t = dir(c3);
    let k = 2 / (Math.hypot(...r1) + Math.hypot(...r2)); if (t[2] * k < 0) k = -k; [r1, r2, t] = [r1, r2, t].map(v => v.map(u => u * k));
    const up3 = [r1[1] * r2[2] - r1[2] * r2[1], r1[2] * r2[0] - r1[0] * r2[2], r1[0] * r2[1] - r1[1] * r2[0]];
    const back = inv3(toImage), px = v => [f * v[0] / v[2] + cx, f * v[1] / v[2] + cy], ratios = [];
    for (const b of up) {
      const q = proj(back, b[0] + b[2] / 2, b[1] + b[3]), v = [0, 1, 2].map(i => r1[i] * q[0] + r2[i] * q[1] + t[i]); if (!(v[2] > 0)) continue;
      // the camera's vertical axis points one of two ways, depending on which way round the pitch was put: take the one that goes up in the picture
      const a = px(v), ends = [1.8, -1.8].map(z => px(v.map((u, i) => u + z * up3[i]))), top = ends[0][1] < ends[1][1] ? ends[0] : ends[1], hh = Math.hypot(top[0] - a[0], top[1] - a[1]);
      if (hh > 0) ratios.push(b[3] / hh);
    }
    if (ratios.length < 5) return { ok: false, ratio: null, spread: null };
    ratios.sort((a, b) => a - b); const at = p => ratios[Math.floor(p * ratios.length)], ratio = at(0.5), spread = at(0.75) / at(0.25);
    return { ok: ratio >= 0.7 && ratio <= 2.2 && spread <= 1.35, ratio, spread };
  }
  /* rgba: Uint8 array of a w x h picture (about 960 wide works best). people (optional): { boxes, cx, cy } in the pixels of this picture. */
  function detect(rgba, w, h, people) {
    const { field, line, post } = masks(rgba, w, h), lines = hough(line, w, h, 16);
    if (lines.length < 4) return { ok: false, reason: 'fewer than four pitch lines found', lines: lines.length };
    const near = dilate(line, w, h, 2), cand = search(lines, near, field, w, h);
    const round0 = centreCandidates(line, near, field, w, h, lines).map(c => Object.assign(c, { centre: true }));
    if (!cand.length && !round0.length) return { ok: false, reason: 'no consistent pitch found', lines: lines.length };
    let total = 0; for (let i = 0; i < line.length; i++) total += line[i];
    // among the best candidates prefer the one that also explains most of the detected line pixels
    let best = null;
    for (const c of cand.slice(0, 80).concat(round0)) {
      const fits = c.centre ? H => plausibleAt(H, 52.5, 34) : plausible;
      let H = refine(c.H, line, near, field, w, h); if (!fits(H)) H = c.H; const s = score(H, near, field, w, h, 4), S = []; score(H, near, field, w, h, 2, S);
      const used = new Set(); for (const [, , x, y] of S) for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) { const u = x + dx, v = y + dy; if (u >= 0 && v >= 0 && u < w && v < h && line[v * w + u]) used.add(v * w + u); }
      const explained = used.size / Math.max(1, total), posts = goalPosts(H, post, w, h), fit = people ? bodies(H, people.boxes, people.cx, people.cy) : null, value = s.total * (0.3 + explained) * (1 + 0.9 * (posts === null ? 0.25 : posts)) * (fit && !fit.ok ? 0.15 : 1);
      if (!best || value > best.value) best = { H, centre: !!c.centre, value, hit: s.hit, miss: s.miss, explained, posts, fit };
    }
    const Hinv = inv3(best.H), fraction = best.hit / Math.max(1, best.hit + best.miss);
    return { ok: true, centre: best.centre, toImage: best.H, toPitch: Hinv, fraction, explained: best.explained, posts: best.posts, hit: best.hit, fit: best.fit, confident: fraction >= 0.75 && best.hit >= 500 && best.explained >= 0.35 && !(best.fit && !best.fit.ok), lines: lines.length };
  }
  // black borders of a screen capture (letterbox, player bars) are cut off before detection
  function content(rgba, w, h) {
    const dark = (x0, y0, dx, dy, n) => { let c = 0, t = 0; for (let i = 0; i < n; i += 3) { const j = 4 * ((y0 + dy * i) * w + x0 + dx * i); t++; if (rgba[j] + rgba[j + 1] + rgba[j + 2] < 75) c++; } return c > 0.85 * t; };
    let x0 = 0, x1 = w, y0 = 0, y1 = h;
    while (x0 < w / 3 && dark(x0, 0, 0, 1, h)) x0++; while (x1 > 2 * w / 3 && dark(x1 - 1, 0, 0, 1, h)) x1--;
    while (y0 < h / 3 && dark(x0, y0, 1, 0, x1 - x0)) y0++; while (y1 > 2 * h / 3 && dark(x0, y1 - 1, 1, 0, x1 - x0)) y1--;
    return [x0, y0, x1 - x0, y1 - y0];
  }
  function resample(rgba, w, box, W, H) {
    const [x0, y0, bw, bh] = box, out = new Uint8ClampedArray(W * H * 4), sx = bw / W, sy = bh / H, nx = Math.max(1, Math.round(sx)), ny = Math.max(1, Math.round(sy));
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let r = 0, g = 0, b = 0;
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const u = x0 + Math.min(bw - 1, Math.floor((x + (i + 0.5) / nx) * sx)), v = y0 + Math.min(bh - 1, Math.floor((y + (j + 0.5) / ny) * sy)), k = 4 * (v * w + u); r += rgba[k]; g += rgba[k + 1]; b += rgba[k + 2]; }
      const k = 4 * (y * W + x), n = nx * ny; out[k] = r / n; out[k + 1] = g / n; out[k + 2] = b / n; out[k + 3] = 255; }
    return out;
  }
  const quality = r => r.fraction * (0.3 + r.explained) * Math.pow(1 + (r.posts === null ? 0.25 : r.posts), 2);     // the goal posts weigh most: UI bars in a screen capture can look like pitch lines
  /* The entry point for a picture of any size: cut borders, try several working widths, keep the best fit. H is returned in the pixels of the input picture. */
  function auto(rgba, w, h, boxes) {
    const box = content(rgba, w, h); let best = null;
    for (const W of [960, 800, 680]) {
      const H = Math.round(box[3] * W / box[2]), s = W / box[2];
      const people = boxes ? { boxes: boxes.map(b => [(b[0] - box[0]) * s, (b[1] - box[1]) * s, b[2] * s, b[3] * s]), cx: W / 2, cy: H / 2 } : null, r = detect(resample(rgba, w, box, W, H), W, H, people);
      if (!r.ok) continue; r.q = quality(r);
      if (!best || (r.confident && !best.confident) || (r.confident === best.confident && r.q > best.q)) { const k = box[2] / W, T = r.toImage;
        const H2 = [T[0] * k + box[0] * T[6], T[1] * k + box[0] * T[7], T[2] * k + box[0] * T[8], T[3] * k + box[1] * T[6], T[4] * k + box[1] * T[7], T[5] * k + box[1] * T[8], T[6], T[7], T[8]];
        best = Object.assign({}, r, { toImage: H2, toPitch: inv3(H2) }); }
    }
    return best || { ok: false, reason: 'no consistent pitch found' };
  }
  /* Follow the camera from one video frame to the next: the previous mapping (pixels of the input) is shifted and zoomed over a small grid until the pitch template covers the new line pixels, then refined.
     Anchored to the pitch itself, so errors do not add up along the clip. Returns ok:false when the lines no longer fit (a cut, a close-up): call auto() then. */
  function track(prevToImage, rgba, w, h) {
    const W = Math.min(960, w), H = Math.round(h * W / w), px = W === w ? rgba : resample(rgba, w, [0, 0, w, h], W, H), { field, line } = masks(px, W, H), near = dilate(line, W, H, 3), k = W / w;
    const P = prevToImage.slice(); for (let i = 0; i < 6; i++) P[i] *= k;
    const moved = (dx, dy, z) => { const ex = W / 2 * (1 - z) + dx, ey = H / 2 * (1 - z) + dy; return [z * P[0] + ex * P[6], z * P[1] + ex * P[7], z * P[2] + ex * P[8], z * P[3] + ey * P[6], z * P[4] + ey * P[7], z * P[5] + ey * P[8], P[6], P[7], P[8]]; };
    let best = { dx: 0, dy: 0, z: 1, s: score(P, near, field, W, H, 10).total };
    const scan = (c, rx, ry, st, zs, step) => { for (const z of zs) for (let dx = c.dx - rx; dx <= c.dx + rx; dx += st) for (let dy = c.dy - ry; dy <= c.dy + ry; dy += st) { const v = score(moved(dx, dy, z), near, field, W, H, step).total - 0.4 * Math.hypot(dx, dy); if (v > best.s) best = { dx, dy, z, s: v }; } };
    scan({ dx: 0, dy: 0 }, 120, 36, 6, [0.95, 0.975, 1, 1.025, 1.05], 14);
    scan(Object.assign({}, best), 6, 6, 2, [best.z - 0.012, best.z, best.z + 0.012], 8);
    const R = refine(moved(best.dx, best.dy, best.z), line, dilate(line, W, H, 2), field, W, H), s = score(R, dilate(line, W, H, 2), field, W, H, 4), fraction = s.hit / Math.max(1, s.hit + s.miss);
    const T = R.slice(); for (let i = 0; i < 6; i++) T[i] /= k;
    const explained = share(R, line, dilate(line, W, H, 3), field, W, H);     // a fit that drifted or slid onto wrong lines leaves most of the white lines unaccounted for
    return { ok: fraction >= 0.55 && s.hit >= 250 && explained >= 0.28 && (plausible(R) || plausibleAt(R, 52.5, 34)), toImage: T, toPitch: inv3(T), fraction, explained, hit: s.hit };
  }
  /* first = auto(...) of the picture; boxes = the people found in it. If the people do not fit the camera that first implies, the calibration is redone with them as a guide.
     The new one is taken only if the people fit it, and (when the first could not even be turned into a camera, which also happens with good fits) it is confident too.
     Otherwise the first is kept, marked not confident. */
  function recheck(rgba, w, h, first, boxes) {
    if (!first || !first.ok) return first;
    const box = content(rgba, w, h), fit = r => bodies(r.toImage, boxes, box[0] + box[2] / 2, box[1] + box[3] / 2), f1 = fit(first);
    if (!f1 || f1.ok) return first;
    const again = auto(rgba, w, h, boxes), f2 = again.ok ? fit(again) : null;
    if (f2 && f2.ok && (again.confident || f1.ratio !== null)) return again;
    return Object.assign({}, first, { confident: false });
  }
  const api = { detect, auto, track, content, proj, bodies, recheck };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.DSPitch = api;
})(typeof window !== 'undefined' ? window : globalThis);
