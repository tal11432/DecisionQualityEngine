// node app/stage0/eval_carrier.js <clip dir> <cache dir of eval_decision.js> <ball_net.onnx>
// Does the app name the right ball carrier? "annotated ball": the carrier rule alone on the true ball positions. "tracked ball": one tap, the ball tracker with its net,
// a new tap after 0.4 s of error. Players and camera come from the cache of eval_decision.js (so run that first).
const fs = require('fs'), path = require('path'), { spawn } = require('child_process'), ort = require('onnxruntime-node');
const S = require('../static/squad.js'), P = require('../static/pitch.js'), V = require('../static/video.js'), B = require('../static/ball.js');
const [dir, cacheDir, netPath] = process.argv.slice(2), labels = JSON.parse(fs.readFileSync(path.join(dir, 'labels.json'))), data = JSON.parse(fs.readFileSync(path.join(cacheDir, path.basename(dir) + '.json'))), W = 1920, H = 1080, size = W * H * 4;
async function* frames() { const p = spawn('ffmpeg', ['-v', 'error', '-i', path.join(dir, '%05d.jpg'), '-f', 'rawvideo', '-pix_fmt', 'rgba', '-']); let buf = Buffer.alloc(size), n = 0, k = 0;
  for await (const chunk of p.stdout) { let o = 0; while (o < chunk.length) { const c = chunk.copy(buf, n, o); n += c; o += c; if (n === size) { if (k % 2 === 0) yield [k, { data: buf, w: W, h: H }]; k++; buf = Buffer.alloc(size); n = 0; } } } }
const truth = k => { const g = labels[k].find(a => a.role === 'ball'); return g ? [g.box[0] + g.box[2] / 2, g.box[1] + g.box[3] / 2] : null; };
const camAt = k => { let c = data[0]; for (const e of data) if (e.k <= k) c = e; return c; };
const onPitch = (k, q) => { const c = camAt(k); if (!c.toPitch) return null; const m = P.proj(c.toPitch, q[0], q[1]); return [m[0], m[1]]; };
(async () => {
  const state = { tracks: [] }, samples = [];
  for (const e of data) { if (!e.players) continue; const t = e.k / 25, dets = e.players.map(p => { const q = P.proj(e.toPitch, p.foot[0], p.foot[1]); return { p: [q[0], q[1]], f: p.foot, h: p.h, down: p.down, color: p.color }; });
    V.link(state, t, dets, q => P.proj(e.toImage, q[0], q[1])); samples.push({ e, t, dets }); }
  state.centres = S.stableTeams(state.tracks.map(tr => tr.colours).flat(), null); V.finalize(state, S, state.centres);
  const net = await ort.InferenceSession.create(netPath), heat = async img => { const x = B.netInput(img), o = await net.run({ x: new ort.Tensor('float32', x.data, [1, 9, x.h, x.w]) }); return B.heatMap(o.heat.data, x, img); };
  const real = [], tracked = []; let tr = null, bad = 0, taps = 0;
  for await (const [k, img] of frames()) {
    const g = truth(k); if (g) { const m = onPitch(k, g); if (m) real.push({ t: k / 25, p: m, lost: false }); }
    let q = null, lost = false;
    if (!tr) { if (g) { tr = B.create(img, g[0], g[1]); taps++; bad = 0; q = g; } }
    else { const r = tr.step(img, await heat(img)); q = [r.x, r.y]; lost = !!r.lost; if (g) { if (Math.hypot(r.x - g[0], r.y - g[1]) < 20) bad = 0; else if (++bad >= 5) tr = null; } }
    if (q) { const m = onPitch(k, q); if (m) tracked.push({ t: k / 25, p: m, lost }); }
  }
  const auto = [];      // no tap at all: the ball path over the whole clip (candidates from ball_candidates.js, if given)
  if (process.env.CAND) { const F = JSON.parse(fs.readFileSync(path.join(process.env.CAND, path.basename(dir) + '.json'))); B.bestPath(F).forEach((q, i) => { if (!q) return; const m = onPitch(F[i].k, [q.x, q.y]); if (m) auto.push({ t: F[i].k / 25, p: m, lost: q.p === 0 }); }); }
  const out = { clip: path.basename(dir), taps };
  for (const [name, list] of [['annotated', real], ['tracked', tracked], ['auto', auto]]) {
    const keys = V.carriersFromBall(state, list); let right = 0, wrong = 0, none = 0;
    for (const { e, t, dets } of samples) {
      const gt = labels[e.k].filter(g => g.pitch && g.pitch[0] !== null), ball = gt.find(g => g.role === 'ball'); if (!ball) continue;
      let me = null, md = 2.0; for (const g of gt.filter(g => g.role === 'player' || g.role === 'goalkeeper')) { const d = Math.hypot(g.pitch[0] - ball.pitch[0], g.pitch[1] - ball.pitch[1]); if (d < md) { md = d; me = g; } }
      if (!me) continue;
      const id = V.carrierAt(keys, t), tk = id === null ? null : state.tracks[id], s = tk && tk.samples.find(s => Math.abs(s.t - t) < 1e-6), d = s && dets.find(d => d.p === s.p);
      if (!d) none++; else if (Math.hypot(d.f[0] - me.box[0] - me.box[2] / 2, d.f[1] - me.box[1] - me.box[3]) < 0.35 * me.box[3] + 6) right++; else wrong++;
    }
    out[name] = [right, wrong, none];
  }
  console.log(JSON.stringify(out));
})();
