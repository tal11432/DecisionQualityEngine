// node app/stage0/eval_pitch.js <dir of .rgba + .json> <out.json> : automatic calibration against the hand-annotated pitch lines; errors in metres on the pitch
const fs = require('fs'), path = require('path'), P = require('../static/pitch.js');
const [dir, out] = process.argv.slice(2);
const LINES = side => { const m = x => side === 'left' ? 105 - x : x, my = y => side === 'left' ? 68 - y : y;        // annotation coordinates -> attacking frame (180 degree turn for a left goal)
  return { [`Side line ${side}`]: ['x', 105], [`Small rect. ${side} main`]: ['x', 99.5], [`Big rect. ${side} main`]: ['x', 88.5],
    [`Small rect. ${side} top`]: ['y', my(24.84)], [`Small rect. ${side} bottom`]: ['y', my(43.16)], [`Big rect. ${side} top`]: ['y', my(13.84)], [`Big rect. ${side} bottom`]: ['y', my(54.16)] }; };
const res = [];
for (const f of fs.readdirSync(dir).filter(f => f.endsWith('.rgba')).sort()) {
  const key = f.slice(0, -5), buf = fs.readFileSync(path.join(dir, f)), w = buf.readUInt32LE(0), h = buf.readUInt32LE(4), ann = JSON.parse(fs.readFileSync(path.join(dir, key + '.json')));
  const count = s => Object.keys(ann).filter(k => k.includes(`rect. ${s}`) || k === `Side line ${s}` || k.startsWith(`Goal ${s}`)).length, side = count('left') >= count('right') ? 'left' : 'right';
  const t0 = Date.now(), r = P.detect(buf.subarray(8), w, h), ms = Date.now() - t0; const row = { key, side, ms, ok: r.ok, confident: !!r.confident };
  if (r.ok) { const errs = []; for (const [name, [axis, val]] of Object.entries(LINES(side))) for (const p of ann[name] || []) { const q = P.proj(r.toPitch, p.x * w, p.y * h); errs.push(Math.abs((axis === 'x' ? q[0] : q[1]) - val)); }
    errs.sort((a, b) => a - b); Object.assign(row, { median: errs[errs.length >> 1], p90: errs[Math.floor(errs.length * 0.9)], H: r.toImage, fraction: r.fraction, explained: r.explained, hit: r.hit, posts: r.posts }); }
  res.push(row);
}
fs.writeFileSync(out, JSON.stringify(res));
const ok = res.filter(r => r.ok), good = r => r.ok && r.median <= 1.0, conf = res.filter(r => r.confident), med = a => a.sort((x, y) => x - y)[a.length >> 1];
console.log(`frames ${res.length}; a fit returned ${ok.length}; median error <= 1 m: ${res.filter(good).length} (${(100 * res.filter(good).length / res.length).toFixed(0)}%); <= 2 m: ${ok.filter(r => r.median <= 2).length}`);
console.log(`marked confident: ${conf.length}, of which within 1 m: ${conf.filter(good).length}; median of the per-frame median error among fits: ${med(ok.map(r => r.median))?.toFixed(2)} m; median time ${med(res.map(r => r.ms))} ms`);
