// node app/stage0/eval_live.js <model.onnx>   the live engine on a clip with two hard cuts: match A, then a black screen, then match B
global.window = global; require('../static/models.js');
const fs = require('fs'), path = require('path'), { spawn } = require('child_process'), ort = require('onnxruntime-node'), L = require('../static/live-engine.js'), S = require('../static/squad.js');
S.CFG.workWidth = 900; const root = path.join(__dirname, '..', '..', 'data', 'clipset'), W = 1280, H = 720, size = W * H * 4;
async function* frames(dir, n) { const p = spawn('ffmpeg', ['-v', 'error', '-framerate', '25', '-i', path.join(dir, '%05d.jpg'), '-frames:v', String(n), '-vf', 'scale=1280:720', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-']); let buf = Buffer.alloc(size), k = 0;
  for await (const c of p.stdout) { let o = 0; while (o < c.length) { const m = c.copy(buf, k, o); k += m; o += m; if (k === size) { yield { data: buf, w: W, h: H }; buf = Buffer.alloc(size); k = 0; } } } }
(async () => {
  const sess = await ort.InferenceSession.create(process.argv[2]), e = L.create(async (d, h, w) => (await sess.run({ input: new ort.Tensor('float32', d, [1, 3, h, w]) })).output.data);
  const parts = [['SNGS-050', 150], [null, 40], ['SNGS-116', 150]]; let n = 0;
  for (const [clip, len] of parts) {
    const lab = clip && JSON.parse(fs.readFileSync(path.join(root, clip, 'labels.json'))), seen = {}; let shown = 0, k = 0, ballOk = 0, ballAll = 0; const cutsBefore = e.cuts;
    const source = clip ? frames(path.join(root, clip), len) : (async function* () { for (let i = 0; i < len; i++) yield { data: Buffer.alloc(size, 16), w: W, h: H }; })();
    for await (const img of source) {
      if (k % 2 === 0) { e.step(img, n / 25); const g = lab && lab[k].find(a => a.role === 'ball');
        if (k === 2 && g) e.tapBall((g.box[0] + g.box[2] / 2) / 1.5, (g.box[1] + g.box[3] / 2) / 1.5);
        const b = e.ball(); if (b && g && k > 2) { ballAll++; if (Math.hypot(b.x - (g.box[0] + g.box[2] / 2) / 1.5, b.y - (g.box[1] + g.box[3] / 2) / 1.5) < 14) ballOk++; } }
      if (k % 20 === 4) { await e.analyse(); e.cycle = 0.8; seen[e.status] = (seen[e.status] || 0) + 1; if (e.result) shown++; }
      k++; n++;
    }
    console.log(`${clip || 'black screen'}: cuts seen ${e.cuts - cutsBefore}; analyses ${JSON.stringify(seen)}; with a recommendation ${shown}; ball right ${ballAll ? Math.round(100 * ballOk / ballAll) + '%' : '-'}; recommendation left on screen at the end: ${e.overlay(n / 25) ? 'yes' : 'no'}`);
  }
})();
