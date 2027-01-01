// node app/stage0/eval_ball.js <clip dir> [every=1]   ball tracked from one tap on the annotated ball; a new tap when it has been wrong for 0.4 s
const fs = require('fs'), path = require('path'), { spawn } = require('child_process'), B = require('../static/ball.js');
const dir = process.argv[2], every = +(process.argv[3] || 1), labels = JSON.parse(fs.readFileSync(path.join(dir, 'labels.json')));
if (process.env.BALL_CFG) Object.assign(B.CFG, JSON.parse(process.env.BALL_CFG));
const W = 1920, H = 1080, size = W * H * 4;
async function* frames() { const p = spawn('ffmpeg', ['-v', 'error', '-framerate', '25', '-i', path.join(dir, '%05d.jpg'), '-f', 'rawvideo', '-pix_fmt', 'rgba', '-']); let buf = Buffer.alloc(size), n = 0;
  for await (const chunk of p.stdout) { let o = 0; while (o < chunk.length) { const c = chunk.copy(buf, n, o); n += c; o += c; if (n === size) { yield { data: buf, w: W, h: H }; buf = Buffer.alloc(size); n = 0; } } } }
const truth = k => { const g = labels[k].find(a => a.role === 'ball'); return g ? [g.box[0] + g.box[2] / 2, g.box[1] + g.box[3] / 2] : null; };
(async () => {
  let k = -1, tr = null, bad = 0, taps = 0, ok = 0, all = 0, first = null, t0 = Date.now(); const limit = Math.max(1, Math.round(10 / every));
  for await (const img of frames()) { k++; if (k % every) continue; const g = truth(k);
    if (!tr) { if (!g) continue; tr = B.create(img, g[0], g[1]); taps++; bad = 0; continue; }
    const r = tr.step(img); if (!g) continue; all++;
    const right = Math.hypot(r.x - g[0], r.y - g[1]) < 20; if (right) { ok++; bad = 0; } else { bad++; if (first === null) first = k / 25; }
    if (bad >= limit) tr = null;      // the user sees it is wrong and taps again
  }
  console.log(`right within 20 px on ${(100 * ok / all).toFixed(0)}% of ${all} frames; taps needed ${taps}; first error at ${first === null ? '-' : first.toFixed(1) + ' s'}; ${((Date.now() - t0) / (all || 1)).toFixed(0)} ms per frame`);
})();
