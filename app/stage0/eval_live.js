// node app/stage0/eval_live.js <model.onnx>   the live engine on a broadcast-like sequence: match A, crowd, close-up, black screen, match B
// (crowd and close-up are enlargements of real frames: a stand area, and one player)
global.window = global; require('../static/models.js');
const fs = require('fs'), path = require('path'), { spawn } = require('child_process'), ort = require('onnxruntime-node'), L = require('../static/live-engine.js'), S = require('../static/squad.js'), V = require('../static/video.js');
S.CFG.workWidth = 900; const root = path.join(__dirname, '..', '..', 'data', 'clipset'), [A, Bc] = (process.env.CLIPS || 'SNGS-050,SNGS-116').split(','), W = 1280, H = 720, size = W * H * 4;
async function* frames(dir, n, vf) { const p = spawn('ffmpeg', ['-v', 'error', '-framerate', '25', '-i', path.join(dir, '%05d.jpg'), '-frames:v', String(n), '-vf', vf || 'scale=1280:720', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-']); let buf = Buffer.alloc(size), k = 0;
  for await (const c of p.stdout) { let o = 0; while (o < c.length) { const m = c.copy(buf, k, o); k += m; o += m; if (k === size) { yield { data: buf, w: W, h: H }; buf = Buffer.alloc(size); k = 0; } } } }
const inv = ([a, b, c, d, e, f, g, h, i]) => { const A = e * i - f * h, B = c * h - b * i, C = b * f - c * e, det = a * A + d * B + g * C; return [A, B, C, f * g - d * i, a * i - c * g, c * d - a * f, d * h - e * g, b * g - a * h, a * e - b * d].map(x => x / det); };
(async () => {
  const sess = await ort.InferenceSession.create(process.argv[2]), e = L.create(async (d, h, w) => (await sess.run({ input: new ort.Tensor('float32', d, [1, 3, h, w]) })).output.data);
  const first = JSON.parse(fs.readFileSync(path.join(root, A, 'labels.json')))[0].filter(g => g.role === 'player').sort((a, b) => b.box[3] - a.box[3])[0].box;
  const zoom = `crop=${Math.round(first[3] * 1.1 * 16 / 9)}:${Math.round(first[3] * 1.1)}:${Math.round(first[0] + first[2] / 2 - first[3] * 1.1 * 8 / 9)}:${Math.round(first[1] - first[3] * 0.05)},scale=1280:720`;
  const parts = [[A, 150], ['crowd', 40, A, 'crop=640:360:0:0,scale=1280:720'], ['close-up', 40, A, zoom], ['black', 40], [Bc, 150]]; let n = 0;
  for (const [name, len, from, vf] of parts) {
    const clip = name.startsWith('SNGS') ? name : null, lab = clip && JSON.parse(fs.readFileSync(path.join(root, clip, 'labels.json'))), seen = {}; let shown = 0, k = 0, ballOk = 0, ballAll = 0; const cutsBefore = e.cuts;
    const source = clip ? frames(path.join(root, clip), len) : from ? frames(path.join(root, from), len, vf) : (async function* () { for (let i = 0; i < len; i++) yield { data: Buffer.alloc(size, 16), w: W, h: H }; })();
    const dirs = { right: 0, wrong: 0, notes: new Set() };
    const camErr = [];
    for await (const img of source) {
      if (k % 2 === 0) { e.step(img, n / 25); const g = lab && lab[k].find(a => a.role === 'ball');
        if (k === 2 && g) e.tapBall((g.box[0] + g.box[2] / 2) / 1.5, (g.box[1] + g.box[3] / 2) / 1.5);
        const b = e.ball(); if (b && g && k > 2) { ballAll++; if (Math.hypot(b.x - (g.box[0] + g.box[2] / 2) / 1.5, b.y - (g.box[1] + g.box[3] / 2) / 1.5) < 14) ballOk++; } }
      if (k % 20 === 4) { await e.analyse(); e.cycle = 0.8; seen[e.status] = (seen[e.status] || 0) + 1; if (e.result) { shown++;
        const o = e.overlay(n / 25), gts = lab[k].filter(g => (g.role === 'player' || g.role === 'goalkeeper') && g.pitch);
        { const P = require('../static/pitch.js'), d = e.result; const errs = gts.map(g => { const H = d.toImage, q = P.proj(inv(H), (g.box[0] + g.box[2] / 2) / 1.5, (g.box[1] + g.box[3]) / 1.5), x = q[0] - 52.5, y = q[1] - 34; return Math.min(Math.hypot(x - g.pitch[0], y - g.pitch[1]), Math.hypot(x + g.pitch[0], y + g.pitch[1])); }).sort((a, b) => a - b); camErr.push(errs[errs.length >> 1].toFixed(1)); }
        const who = o.from && gts.map(g => [Math.hypot((g.box[0] + g.box[2] / 2) / 1.5 - o.from[0], (g.box[1] + g.box[3]) / 1.5 - o.from[1]), g]).sort((a, b) => a[0] - b[0])[0];
        const xs = gts.filter(g => g.role === 'player').map(g => g.pitch[0]).sort((a, b) => a - b), defending = xs[xs.length >> 1] > 0 ? 'right' : 'left';
        if (who && who[0] < 30 && who[1].role === 'player') { const expected = who[1].team === defending; dirs[expected === e.result.away ? 'right' : 'wrong']++; dirs.notes.add(`carrier is ${who[1].team}, goal defended by ${defending}, said away=${e.result.away}`); } } }
      k++; n++;
    }
    // truth: team "left" defends the goal at negative x; the view of a goal is the side most people are on
    let truth = '';
    if (lab) { const mx = lab[0].filter(g => g.pitch && g.role === 'player').map(g => g.pitch[0]).sort((a, b) => a - b), view = mx[mx.length >> 1] > 0 ? 'right' : 'left';
      const d = e.match.centres ? V.defenderOf(e.match, view === 'left' ? 'left' : 'right') : null, kit = t => { const ks = []; for (const g of lab[0]) if (g.role === 'player' && g.team === t) ks.push(g); return ks; };
      truth = `; defending team found ${d === null ? 'no' : 'yes'}, evidence ${e.match.evidence.toFixed(1)}; direction right ${dirs.right}, wrong ${dirs.wrong} (${[...dirs.notes].join('; ')})`; e.match = V.newMatch(); }
    if (camErr.length) console.log(`${name}: median position error (m) under each recommendation: ${camErr.join(' ')}`);
    console.log(`${name}: cuts seen ${e.cuts - cutsBefore}; analyses ${JSON.stringify(seen)}; with a recommendation ${shown}; ball right ${ballAll ? Math.round(100 * ballOk / ballAll) + '%' : '-'}; recommendation left on screen at the end: ${e.overlay(n / 25) ? 'yes' : 'no'}${truth}`);
  }
})();
