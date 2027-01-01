// node app/stage0/eval_teams.js <split>   team classification on annotated boxes of data/teamset/<split> (no detector), for several colour descriptors
const fs = require('fs'), path = require('path'), S = require('../static/squad.js');
const split = process.argv[2], root = path.join(__dirname, '..', '..', 'data', 'teamset', split), W = 1920, H = 1080;
const isGrass = (r, g, b) => g > r * 1.03 && g > b * 1.12 && g > 40;

// pixels of a window of the box, optionally dropping what looks like the ground around this player
function pixels(img, b, x0, x1, y0, y1, ground) {
  const out = [], bw = b[2] - b[0], bh = b[3] - b[1];
  for (let j = 0; j < 20; j++) for (let i = 0; i < 12; i++) { const u = Math.round(b[0] + bw * (x0 + (x1 - x0) * i / 11)), v = Math.round(b[1] + bh * (y0 + (y1 - y0) * j / 19)); if (u < 0 || v < 0 || u >= img.w || v >= img.h) continue;
    const k = 4 * (v * img.w + u), r = img.data[k], g = img.data[k + 1], bl = img.data[k + 2];
    if (ground ? Math.hypot((r - g) - ground[0], (g - bl) - ground[1], 0.5 * ((r + g + bl) / 3 - ground[2])) < 22 : isGrass(r, g, bl)) continue; out.push([r, g, bl]); }
  return out;
}
const med = a => { a.sort((x, y) => x - y); return a[a.length >> 1]; };
function groundOf(img, b) {
  const R = [], G = [], L = [], bw = b[2] - b[0], bh = b[3] - b[1];
  for (let j = 0; j <= 10; j++) for (const x of [b[0] - bw * 0.35, b[2] + bw * 0.35]) { const u = Math.round(x), v = Math.round(b[1] + bh * (0.35 + 0.75 * j / 10)); if (u < 0 || v < 0 || u >= img.w || v >= img.h) continue; const k = 4 * (v * img.w + u), r = img.data[k], g = img.data[k + 1], bl = img.data[k + 2]; R.push(r - g); G.push(g - bl); L.push((r + g + bl) / 3); }
  return R.length ? [med(R), med(G), med(L)] : null;
}
// histogram: 8 hues x 2 lightness for coloured pixels, 4 levels for grey ones
function hist(px) {
  const h = new Array(20).fill(0); if (px.length < 8) return null;
  for (const [r, g, b] of px) { const mx = Math.max(r, g, b), mn = Math.min(r, g, b), c = mx - mn;
    if (c < 30 || c < 0.22 * mx) h[16 + Math.min(3, Math.floor((r + g + b) / 3 / 64))]++;
    else { let t = mx === r ? ((g - b) / c + 6) % 6 : mx === g ? (b - r) / c + 2 : (r - g) / c + 4; const q = t / 6 * 8, i = Math.floor(q) % 8, f = q - Math.floor(q), l = mx > 120 ? 8 : 0; h[l + i] += 1 - f; h[l + (i + 1) % 8] += f; } }
  return h.map(v => Math.sqrt(v / px.length));
}
const lab = (px, wl) => px.length < 6 ? null : [med(px.map(p => (p[0] + p[1] + p[2]) * wl)), med(px.map(p => (p[0] - p[1]) / 2)), med(px.map(p => (p[0] + p[1] - 2 * p[2]) / 4))];
const both = (a, b) => a && b ? a.concat(b) : null;
const DESCRIPTORS = {
  'old (median shirt+shorts)': (img, b) => lab(pixels(img, b, .25, .75, .22, .6, null), 0.1),
  'median, torso + shorts apart': (img, b) => { const g = groundOf(img, b); return both(lab(pixels(img, b, .3, .7, .2, .45, g), 0.1), lab(pixels(img, b, .3, .7, .52, .66, g), 0.1)); },
  'same, lightness counts more': (img, b) => { const g = groundOf(img, b); return both(lab(pixels(img, b, .3, .7, .2, .45, g), 0.2), lab(pixels(img, b, .3, .7, .52, .66, g), 0.2)); },
  'histogram, torso': (img, b) => hist(pixels(img, b, .28, .72, .18, .48, groundOf(img, b))),
  'histogram, torso + shorts': (img, b) => { const g = groundOf(img, b); const a = hist(pixels(img, b, .28, .72, .18, .48, g)), s = hist(pixels(img, b, .28, .72, .5, .66, g)); return a && s ? a.concat(s.map(v => v * 0.7)) : null; },
};
const dist = (a, b) => Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0));
// two clusters from every starting pair, distances capped at a quantile so that officials and keepers do not pull the centres
function cluster(F) {
  if (F.length < 3) return null; const step = Math.max(1, Math.floor(F.length / 30)), seeds = F.filter((_, i) => i % step === 0), ds = [];
  for (let i = 0; i < seeds.length; i++) for (let j = i + 1; j < seeds.length; j++) ds.push(dist(seeds[i], seeds[j]));
  ds.sort((a, b) => a - b); const cap = ds[Math.floor(ds.length * 0.75)]; let best = null;
  for (let i = 0; i < seeds.length; i++) for (let j = i + 1; j < seeds.length; j++) { let c = [seeds[i], seeds[j]];
    for (let it = 0; it < 5; it++) c = c.map((m, t) => { const mine = F.filter(f => dist(f, c[t]) <= dist(f, c[1 - t]) && dist(f, c[t]) < cap); return mine.length ? m.map((_, q) => mine.reduce((s, f) => s + f[q], 0) / mine.length) : m; });
    const cost = F.reduce((s, f) => s + Math.min(dist(f, c[0]), dist(f, c[1]), cap), 0); if (!best || cost < best.cost) best = { c, cost }; }
  return best.c;
}
const seqs = fs.readdirSync(root).filter(s => fs.existsSync(path.join(root, s, 'all.rgba'))).sort();
const res = {};
for (const seq of seqs) {
  const raw = fs.readFileSync(path.join(root, seq, 'all.rgba')), labels = JSON.parse(fs.readFileSync(path.join(root, seq, 'labels.json')));
  const frames = labels.map((l, j) => ({ img: { data: raw.subarray(j * W * H * 4, (j + 1) * W * H * 4), w: W, h: H }, people: l.map(p => ({ role: p.role, team: p.team, box: [p.box[0], p.box[1], p.box[0] + p.box[2], p.box[1] + p.box[3]] })) }));
  for (const [name, fn] of Object.entries(DESCRIPTORS)) {
    const feats = frames.map(f => f.people.map(p => fn(f.img, p.box)));
    // 'first frame': kits decided on the first frame with at least 12 people (what the tool did), by its own clustering; 'all frames': on every frame of the sequence
    const first = feats[Math.max(0, feats.findIndex(f => f.filter(x => x).length >= 12))].filter(x => x);
    for (const [how, pool] of [['first frame', first], ['all frames', feats.flat().filter(x => x)]]) {
      const c = name.startsWith('old') && how === 'first frame' ? S.teams(pool) : cluster(pool); const key = name + ' | ' + how; const r = res[key] = res[key] || { n: 0, ok: 0, per: [] };
      const hits = [0, 0]; let n = 0;
      frames.forEach((f, j) => f.people.forEach((p, i) => { if (p.role !== 'player') return; n++; const x = feats[j][i]; if (!x || !c) return; const t = dist(x, c[0]) <= dist(x, c[1]) ? 0 : 1; hits[(t === 0) === (p.team === 'left') ? 0 : 1]++; }));
      const ok = Math.max(...hits); r.n += n; r.ok += ok; r.per.push(ok / n);
    }
  }
}
// the tool's own descriptor and clustering (squad.js), all frames pooled: team accuracy after rejection, and how often officials and keepers get a team
const tool = { n: 0, ok: 0, other: 0 }; const TH = +process.env.TH || S.CFG.otherShirt;
for (const seq of seqs) {
  const raw = fs.readFileSync(path.join(root, seq, 'all.rgba')), labels = JSON.parse(fs.readFileSync(path.join(root, seq, 'labels.json')));
  const all = labels.map((l, j) => { const img = { data: raw.subarray(j * W * H * 4, (j + 1) * W * H * 4), w: W, h: H }; return l.map(p => ({ role: p.role, team: p.team, col: S.shirt(img, [p.box[0], p.box[1], p.box[0] + p.box[2], p.box[1] + p.box[3]]) })); }).flat();
  const c = S.stableTeams(all.map(p => p.col).filter(Boolean), null), hits = [0, 0];
  for (const p of all) { const t = p.col && c && Math.min(S.dist(p.col, c[0]), S.dist(p.col, c[1])) < TH ? S.nearer(p.col, c) : null;
    if (p.role === 'player') { tool.n++; if (t !== null) hits[(t === 0) === (p.team === 'left') ? 0 : 1]++; } else { tool.o = (tool.o || 0) + 1; if (t !== null) tool.other++; } }
  tool.ok += Math.max(...hits);
}
console.log(`${split} tool (threshold ${TH}): outfield players in the right team ${(100 * tool.ok / tool.n).toFixed(1)}%; officials and keepers given a team ${(100 * tool.other / tool.o).toFixed(0)}% of ${tool.o}`);
if (process.env.ONLY_TOOL) process.exit(0);
console.log(`${split}: ${seqs.length} sequences; share of annotated outfield players put in the right team (per sequence the better of the two namings)`);
for (const [k, r] of Object.entries(res)) console.log(`  ${k.padEnd(48)} ${(100 * r.ok / r.n).toFixed(1)}%   sequences at 90% or more: ${r.per.filter(v => v >= 0.9).length}/${r.per.length}`);
