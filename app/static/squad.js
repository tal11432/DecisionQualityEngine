/* Who is on the picture (roadmap stage 2): all people by tiled YOLOX inference, shirt-colour teams, goalkeeper. The ball is NOT detected: the general model and a football model found it in only about a fifth of test frames, so the user taps the carrier.
   Pure JavaScript; the model is injected as `run(Float32Array, H, W) -> Promise<Float32Array>` so the same code runs in the browser (onnxruntime-web) and in node (evaluation).
   Input picture: {data: RGBA bytes, w, h}. `calib` (optional): {toPitch: 3x3 image -> metres in the attacking frame, confident} from pitch.js; people are filtered by pitch bounds only when it is confident. Nothing here was fitted; settings were chosen on data/playerset/valid. */
(function (root) {
  // the detector's input: 416x544 for the small model (video, live), 640x640 for the larger one the picture page can use
  let TW = 416, TH = 544;
  const CFG = { tile: [416, 544], workWidth: 1600, personConf: 0.25, oddShirt: 16, otherShirt: 34, cap: 30, nmsIou: 0.55, nmsIn: 0.8, grass: 0.25, doubt: 0.7 };

  // bilinear sample of the source window (sx, sy, sw, sh) into the model's BGR tensor; outside the picture stays grey
  function tensor(img, sx, sy, sw, sh) {
    const d = new Float32Array(3 * TW * TH).fill(128), P = TW * TH, { data, w, h } = img;
    for (let y = 0; y < TH; y++) { const v = sy + (y + 0.5) * sh / TH - 0.5; if (v < -0.5 || v > h - 0.5) continue; const v0 = Math.max(0, Math.floor(v)), v1 = Math.min(h - 1, v0 + 1), fv = Math.max(0, v - v0);
      for (let x = 0; x < TW; x++) { const u = sx + (x + 0.5) * sw / TW - 0.5; if (u < -0.5 || u > w - 0.5) continue; const u0 = Math.max(0, Math.floor(u)), u1 = Math.min(w - 1, u0 + 1), fu = Math.max(0, u - u0);
        const a = 4 * (v0 * w + u0), b = 4 * (v0 * w + u1), c = 4 * (v1 * w + u0), e = 4 * (v1 * w + u1), i = y * TW + x;
        for (let k = 0; k < 3; k++) d[(2 - k) * P + i] = (data[a + k] * (1 - fu) + data[b + k] * fu) * (1 - fv) + (data[c + k] * (1 - fu) + data[e + k] * fu) * fv; } }
    return d;
  }
  let grid = null;
  function makeGrid() { const g = []; for (const s of [8, 16, 32]) for (let y = 0; y < TH / s; y++) for (let x = 0; x < TW / s; x++) g.push([x, y, s]); return g; }
  async function infer(img, run, sx, sy, sw, sh, out) {
    const o = await run(tensor(img, sx, sy, sw, sh), TH, TW), kx = sw / TW, ky = sh / TH; if (!grid) grid = makeGrid();
    for (let i = 0; i < grid.length; i++) { const p = i * 85, obj = o[p + 4]; if (obj < 0.02) continue; const person = obj * o[p + 5];
      if (person < CFG.personConf) continue; const g = grid[i], cx = (o[p] + g[0]) * g[2], cy = (o[p + 1] + g[1]) * g[2], bw = Math.exp(o[p + 2]) * g[2], bh = Math.exp(o[p + 3]) * g[2];
      const box = [sx + (cx - bw / 2) * kx, sy + (cy - bh / 2) * ky, sx + (cx + bw / 2) * kx, sy + (cy + bh / 2) * ky];
      const cut = cx - bw / 2 < 3 || cy - bh / 2 < 3 || cx + bw / 2 > TW - 3 || cy + bh / 2 > TH - 3;          // touches the tile edge: probably half a player
      out.people.push({ box, score: person * (cut ? 0.6 : 1) }); }
  }
  const area = b => (b[2] - b[0]) * (b[3] - b[1]);
  const inter = (a, b) => Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  function nms(list) {
    list.sort((a, b) => b.score - a.score); const keep = [];
    for (const d of list) if (keep.every(k => { const i = inter(k.box, d.box); return i / (area(k.box) + area(d.box) - i + 1e-9) < CFG.nmsIou && i / (Math.min(area(k.box), area(d.box)) + 1e-9) < CFG.nmsIn; })) keep.push(d);
    return keep;
  }
  const isGrass = (r, g, b) => g > r * 1.03 && g > b * 1.12 && g > 40;
  function grassAround(img, x, y, rx, ry) { let on = 0, all = 0; for (let j = -2; j <= 2; j++) for (let i = -3; i <= 3; i++) { const u = Math.round(x + i * rx / 3), v = Math.round(y + j * ry / 2); if (u < 0 || v < 0 || u >= img.w || v >= img.h) continue; const k = 4 * (v * img.w + u); all++; if (isGrass(img.data[k], img.data[k + 1], img.data[k + 2])) on++; } return all ? on / all : 0; }
  const project = (T, p) => { const w = T[6] * p[0] + T[7] * p[1] + T[8]; return [(T[0] * p[0] + T[1] * p[1] + T[2]) / w, (T[3] * p[0] + T[4] * p[1] + T[5]) / w]; };

  /* Kit colour: medians of the shirt and, separately, of the shorts, in a lightness/opponent space where lightness counts little (shadows). Pixels that look like the ground
     just left and right of this player are dropped first, which copes with shade and with grass the fixed rule misses. Chosen on annotated frames (stage0/team_test_results.txt). */
  const median = a => { a.sort((x, y) => x - y); return a[a.length >> 1]; };
  function groundOf(img, b) {
    const R = [], G = [], L = [], bw = b[2] - b[0], bh = b[3] - b[1];
    for (let j = 0; j <= 10; j++) for (const x of [b[0] - bw * 0.35, b[2] + bw * 0.35]) { const u = Math.round(x), v = Math.round(b[1] + bh * (0.35 + 0.75 * j / 10)); if (u < 0 || v < 0 || u >= img.w || v >= img.h) continue; const k = 4 * (v * img.w + u), r = img.data[k], g = img.data[k + 1], bl = img.data[k + 2]; R.push(r - g); G.push(g - bl); L.push((r + g + bl) / 3); }
    return R.length ? [median(R), median(G), median(L)] : null;
  }
  function part(img, b, top, bottom, ground) {
    const L = [], A = [], B = [], bw = b[2] - b[0], bh = b[3] - b[1];
    for (let j = 0; j < 20; j++) for (let i = 0; i < 12; i++) { const u = Math.round(b[0] + bw * (0.3 + 0.4 * i / 11)), v = Math.round(b[1] + bh * (top + (bottom - top) * j / 19)); if (u < 0 || v < 0 || u >= img.w || v >= img.h) continue;
      const k = 4 * (v * img.w + u), r = img.data[k], g = img.data[k + 1], bl = img.data[k + 2];
      if (ground ? Math.hypot((r - g) - ground[0], (g - bl) - ground[1], 0.5 * ((r + g + bl) / 3 - ground[2])) < 22 : isGrass(r, g, bl)) continue; L.push((r + g + bl) * 0.1); A.push((r - g) / 2); B.push((r + g - 2 * bl) / 4); }
    return L.length < 6 ? null : [median(L), median(A), median(B)];
  }
  function shirt(img, box) { const g = groundOf(img, box), top = part(img, box, 0.2, 0.45, g), legs = part(img, box, 0.52, 0.66, g); return top && (legs || top).length ? top.concat(legs || top) : null; }
  const dist = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return Math.sqrt(s * 3 / a.length); };     // on the scale of one 3-component colour
  // the two team colours: 2-means from every starting pair, with a capped distance so that officials and keepers do not pull the centres
  function teams(cols) {
    const F = cols.filter(c => c); if (F.length < 3) return null; let best = null;
    for (let i = 0; i < F.length; i++) for (let j = i + 1; j < F.length; j++) { let c = [F[i], F[j]];
      for (let it = 0; it < 6; it++) c = c.map((m, t) => { const mine = F.filter(f => dist(f, c[t]) <= dist(f, c[1 - t]) && dist(f, c[t]) < CFG.cap); return mine.length ? m.map((_, q) => mine.reduce((s, f) => s + f[q], 0) / mine.length) : m; });
      const cost = F.reduce((s, f) => s + Math.min(dist(f, c[0]), dist(f, c[1]), CFG.cap), 0); if (!best || cost < best.cost) best = { c, cost }; }
    return best.c;
  }

  // the kits of a match from all colours seen so far; the order of `previous` is kept, so that "team 0" stays the same team
  function stableTeams(cols, previous) {
    const step = Math.max(1, Math.floor(cols.length / 110)), c = teams(cols.filter((_, i) => i % step === 0));
    if (!c || !previous) return c || previous || null;
    return dist(c[0], previous[0]) + dist(c[1], previous[1]) <= dist(c[0], previous[1]) + dist(c[1], previous[0]) ? c : [c[1], c[0]];
  }

  async function analyze(img, run, calib, onStatus, fixedCentres) {
    const [tw, th] = CFG.tile; if (tw !== TW || th !== TH) { TW = tw; TH = th; grid = null; }
    const k = CFG.workWidth / img.w, sw = TW / k, sh = TH / k, out = { people: [] };
    const xs = [], ys = [], steps = (len, size) => { const n = Math.max(1, Math.ceil((len - size * 0.15) / (size * 0.85))), a = []; for (let i = 0; i < n; i++) a.push(n === 1 ? (len - size) / 2 : i * (len - size) / (n - 1)); return a; };
    xs.push(...steps(img.w, sw)); ys.push(...steps(img.h, sh));
    let done = 0; const total = xs.length * ys.length;
    for (const y of ys) for (const x of xs) { onStatus && onStatus(`מחפש שחקנים... ${++done}/${total}`); await infer(img, run, x, y, sw, sh, out); }
    // people standing on the pitch
    const onGrass = nms(out.people).filter(p => { const b = p.box; return grassAround(img, (b[0] + b[2]) / 2, b[3], Math.max(8, b[2] - b[0]), Math.max(6, (b[3] - b[1]) * 0.2)) >= CFG.grass; });
    // a caller may look at the people before settling the calibration (their size has to fit the camera it implies)
    if (typeof calib === 'function') calib = calib(onGrass.map(p => [p.box[0], p.box[1], p.box[2] - p.box[0], p.box[3] - p.box[1]]));
    let people = onGrass, doubt = false;
    if (calib && calib.toPitch && calib.confident) {
      const inside = onGrass.filter(p => { const q = project(calib.toPitch, [(p.box[0] + p.box[2]) / 2, p.box[3]]); return q[0] > -4 && q[0] < 106.5 && q[1] > -1.5 && q[1] < 69.5; });
      // hardly anyone who stands on grass is off a football pitch: if the calibration says many are, it is the calibration that is wrong
      doubt = onGrass.length >= 4 && inside.length < CFG.doubt * onGrass.length; if (!doubt) people = inside;
    }
    const players = people.map(p => { const b = p.box, wide = b[2] - b[0] > 1.2 * (b[3] - b[1]);
      return { box: b, score: p.score, down: wide, foot: wide ? [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] : [(b[0] + b[2]) / 2, b[3]], color: shirt(img, b) }; });
    const r = { players, centres: fixedCentres || teams(players.map(p => p.color)) };     // in a video the first frame's kit colours are kept
    r.doubt = doubt; assignTeams(r, doubt ? null : calib);
    return r;
  }
  /* team 0 / 1 by shirt; what matches neither is the keeper (inside the penalty area, closest to the goal) or an official */
  function assignTeams(r, calib) {
    const c = r.centres;
    r.players.forEach(p => { p.team = null; p.role = 'other'; if (!c || !p.color) return; const d = [dist(p.color, c[0]), dist(p.color, c[1])], t = d[0] <= d[1] ? 0 : 1; if (d[t] < CFG.otherShirt) { p.team = t; p.role = 'player'; } });
    if (!calib || !calib.toPitch) return;
    // the keeper stands nearest his goal line: position counts for more than the shirt, which only has to differ somewhat from both kits (rule chosen on annotated frames, stage0/keeper_test_results.txt)
    let gk = null;
    for (const p of r.players) { const q = project(calib.toPitch, p.foot); p.pitch = q; if (q[0] < 92 || Math.abs(q[1] - 34) > 14) continue;
      // no colour at all means the kit is as green as the grass (it was masked out): that is odd too
      const odd = !c || !p.color ? 30 : Math.min(dist(p.color, c[0]), dist(p.color, c[1]));
      const value = 0.5 * Math.min(odd, 60) - 3 * (105 - q[0]) - Math.abs(q[1] - 34); if (!gk || value > gk.value) gk = { p, value, odd }; }
    if (gk && gk.odd < CFG.oddShirt) gk = null;
    if (gk) { gk.p.role = 'gk'; gk.p.team = null; }
  }
  /* mate / opp / gk for a given carrier (index into r.players): the carrier's shirt is "us", attacking the visible goal */
  function label(r, carrier) {
    const me = r.players[carrier], mine = me ? me.team : null;
    return r.players.map((p, i) => i === carrier ? 'carrier' : p.role === 'gk' ? 'gk' : p.team === null || mine === null ? null : p.team === mine ? 'mate' : 'opp');
  }
  // the team whose colour is closer: used for a player the user points at, who is certainly on one of the two teams
  const nearer = (color, centres) => color && centres ? (dist(color, centres[0]) <= dist(color, centres[1]) ? 0 : 1) : null;
  /* Who has the ball in a single picture: the strongest ball-detector peak of the picture, at the feet of one person and clearly stronger than any near someone else.
     Only a suggestion (stage0/ball_test_results.txt): on frames where someone had the ball it was made for 30% and was right for 16 of 17; on frames where nobody had it,
     it was still made for 8%. Limits chosen on those same frames. peaks: [x, y, p], strongest first; players: { box }. */
  function suggestCarrier(peaks, players) {
    const opts = [];
    for (const [x, y, p] of peaks) players.forEach((q, i) => { const b = q.box, h = b[3] - b[1], d = Math.hypot(x - (b[0] + b[2]) / 2, (y - (b[1] + h * 0.95)) * 1.3) / h; if (d < 0.6) opts.push([p * (1 - d), p, i]); });
    if (!opts.length) return null; opts.sort((a, b) => b[0] - a[0]); const best = opts[0], second = opts.find(o => o[2] !== best[2]);
    return best[1] >= 0.5 && best[1] >= 0.99 * peaks[0][2] && (!second || best[0] >= 1.5 * second[0]) ? best[2] : null;
  }
  const api = { suggestCarrier, analyze, label, assignTeams, nearer, stableTeams, dist, infer, nms, shirt, teams, grassAround, CFG };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.DSSquad = api;
})(typeof window !== 'undefined' ? window : globalThis);
