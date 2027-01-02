// node app/stage0/eval_calib_clips.js [every] [offset]   automatic still calibration on annotated clip frames (data/clipset): median distance of the annotated feet from their true pitch
// positions, without and with the check on the height of the people (their annotated boxes stand in for the detector).
const fs = require('fs'), path = require('path'), { spawnSync } = require('child_process');
const P = require('../static/pitch.js'), every = +(process.argv[2] || 15), offset = +(process.argv[3] || every >> 1), root = path.join(__dirname, '../../data/clipset');
const inv = ([a, b, c, d, e, f, g, h, i]) => { const A = e * i - f * h, B = c * h - b * i, C = b * f - c * e, det = a * A + d * B + g * C; return [A, B, C, f * g - d * i, a * i - c * g, c * d - a * f, d * h - e * g, b * g - a * h, a * e - b * d].map(x => x / det); };
const blank = () => ({ n: 0, sure: 0, sureOk: 0, sureBad: 0, ok: 0, bad: 0 }), t = { lines: blank(), people: blank() };
for (const clip of fs.readdirSync(root).sort()) {
  const lab = JSON.parse(fs.readFileSync(path.join(root, clip, 'labels.json')));
  for (let k = offset; k < lab.length; k += every) {
    const who = lab[k].filter(g => g.pitch && (g.role === 'player' || g.role === 'goalkeeper')); if (who.length < 4) continue;
    const data = spawnSync('ffmpeg', ['-v', 'error', '-i', path.join(root, clip, String(k).padStart(5, '0') + '.jpg'), '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'], { maxBuffer: 1 << 26 }).stdout;
    const first = P.auto(data, 1920, 1080), boxes = lab[k].map(g => g.box);
    const second = P.recheck(data, 1920, 1080, first, boxes);
    const errs = [];
    for (const [name, r] of [['lines', first], ['people', second]]) {
      const s = t[name]; s.n++; let err = null;
      if (r.ok) { const M = inv(r.toImage); const e = who.map(g => { const q = P.proj(M, g.box[0] + g.box[2] / 2, g.box[1] + g.box[3]), x = q[0] - 52.5, y = q[1] - 34; return Math.min(Math.hypot(x - g.pitch[0], y - g.pitch[1]), Math.hypot(x + g.pitch[0], y + g.pitch[1])); }).sort((a, b) => a - b); err = e[e.length >> 1]; }
      if (err !== null && err <= 2) s.ok++; if (err !== null && err > 5) s.bad++;
      if (r.ok && r.confident) { s.sure++; if (err <= 2) s.sureOk++; if (err > 5) s.sureBad++; }
      errs.push((err === null ? 'none' : err.toFixed(1)) + (r.ok && r.confident ? ' sure' : ''));
    }
    console.log(clip, k, errs.join(' -> '));
  }
}
for (const [name, s] of Object.entries(t)) console.log('TOTAL', name, JSON.stringify(s));
