// node app/stage0/eval_decision.js <clip dir with jpg + labels.json> <yolox.onnx> <cache dir>
// End to end: is the recommendation made from the video the one that the annotated positions would give? The video path is the video page's (camera, detection, linking, kits);
// the carrier is picked for both from the annotations (a perfect tap), so ball tracking is not part of this number.
const fs = require('fs'), path = require('path'), { spawn } = require('child_process'), ort = require('onnxruntime-node');
globalThis.window = globalThis; require('../static/models.js'); delete globalThis.window;
const S = require('../static/squad.js'), P = require('../static/pitch.js'), V = require('../static/video.js'), B = require('../static/ball.js'), DS = require('../static/engine.js'), Live = require('../static/live-engine.js');
const [dir, model, cacheDir] = process.argv.slice(2), labels = JSON.parse(fs.readFileSync(path.join(dir, 'labels.json'))), W = 1920, H = 1080, size = W * H * 4;
async function* frames() { const p = spawn('ffmpeg', ['-v', 'error', '-framerate', '25', '-i', path.join(dir, '%05d.jpg'), '-f', 'rawvideo', '-pix_fmt', 'rgba', '-']); let buf = Buffer.alloc(size), n = 0, k = 0;
  for await (const chunk of p.stdout) { let o = 0; while (o < chunk.length) { const c = chunk.copy(buf, n, o); n += c; o += c; if (n === size) { if (k % 5 === 0) yield [k, { data: buf, w: W, h: H }]; k++; buf = Buffer.alloc(size); n = 0; } } } }
// the app's own analysis of the clip (slow, so cached)
async function analyse() {
  const cache = path.join(cacheDir, path.basename(dir) + '.json'); if (fs.existsSync(cache)) return JSON.parse(fs.readFileSync(cache));
  const sess = await ort.InferenceSession.create(model), run = async (d, h, w) => (await sess.run({ [sess.inputNames[0]]: new ort.Tensor('float32', d, [1, 3, h, w]) }))[sess.outputNames[0]].data;
  if (process.env.TILE) S.CFG.tile = [+process.env.TILE, +process.env.TILE];     // 640 for the larger detector (give a fresh cache dir)
  const out = []; let prev = null, i = 0;
  for await (const [k, img] of frames()) {
    let cam = prev ? P.track(prev, img.data, W, H) : null, fresh = null; if (!cam || !cam.ok) { const a = P.auto(img.data, W, H); cam = fresh = a.ok && a.confident ? a : null; }
    let r = null;
    if (cam && (fresh || i % 2 === 0)) r = await S.analyze(img, run, boxes => { if (fresh && !process.env.NOCHECK) { const g = P.recheck(img.data, W, H, fresh, boxes); cam = g.ok && g.confident ? g : null; } return cam && { toPitch: cam.toPitch, confident: true }; }, null, null);
    const entry = { k, toImage: cam ? cam.toImage : null, toPitch: cam ? cam.toPitch : null }; prev = cam ? cam.toImage : prev;
    if (cam && r && i % 2 === 0) entry.players = r.players.map(p => ({ foot: p.foot, h: p.box[3] - p.box[1], down: p.down, color: p.color }));
    out.push(entry); i++;
  }
  fs.writeFileSync(cache, JSON.stringify(out)); return out;
}
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), clamp = q => [Math.max(0, Math.min(120, q[0])), Math.max(0, Math.min(80, q[1]))], inside = q => q[0] >= -3 && q[0] <= 123 && q[1] >= -3 && q[1] <= 83;
const metres = (a, b) => Math.hypot((a[0] - b[0]) * 105 / 120, (a[1] - b[1]) * 68 / 80);
(async () => {
  const data = await analyse(), samples = [], shots = []; let state = null, prev = null;
  for (const e of data) {
    if (!e.players) continue; const t = e.k / 25, dets = e.players.map(p => { const q = P.proj(e.toPitch, p.foot[0], p.foot[1]); return { p: [q[0], q[1]], f: p.foot, h: p.h, down: p.down, color: p.color }; });
    // as on the video page: a re-fit that puts the pitch the other way round starts a new shot
    if (!state || V.flipped(prev, e.toPitch, W, H, P.proj)) { state = { tracks: [] }; shots.push(state); } prev = e.toPitch;
    V.link(state, t, dets, q => P.proj(e.toImage, q[0], q[1])); samples.push({ e, t, dets, state });
  }
  const centres = S.stableTeams(shots.flatMap(s => s.tracks.map(tr => tr.colours).flat()), null); for (const s of shots) V.finalize(s, S, centres);
  const tally = {}, add = (name, r) => { const a = tally[name] || (tally[name] = { n: 0, none: 0, mn: 0, msame: 0, mregret: [], same: 0, sameKind: 0, regret: [], err: [] }); a.n++; if (!r) { a.none++; return; } if (r.matters) { a.mn++; a.msame += r.same; a.mregret.push(r.regret); } a.same += r.same; a.sameKind += r.sameKind; a.regret.push(r.regret); a.err.push(r.err); };
  let used = 0, skipped = 0; const ghost = [0, 0, 0, 0];
  for (const { e, t, dets, state } of samples) {
    const gt = labels[e.k].filter(g => g.pitch && g.pitch[0] !== null), ball = gt.find(g => g.role === 'ball'), people = gt.filter(g => g.role === 'player' || g.role === 'goalkeeper');
    if (!ball || !people.length) { skipped++; continue; }
    let sign = null; { let best = 1e9; for (const s of [[1, 1], [-1, -1], [1, -1], [-1, 1]]) { const err = people.map(g => { const q = P.proj(e.toPitch, g.box[0] + g.box[2] / 2, g.box[1] + g.box[3]); return dist(q, [52.5 + s[0] * g.pitch[0], 34 + s[1] * g.pitch[1]]); }).sort((x, y) => x - y)[people.length >> 1]; if (err < best) { best = err; sign = s; } } }
    const at = g => V.SB([52.5 + sign[0] * g.pitch[0], 34 + sign[1] * g.pitch[1]]);
    let me = null, md = 2.0; for (const g of people) { const d = metres(at(g), at(ball)); if (d < md) { md = d; me = g; } }
    if (!me) { skipped++; continue; }
    const truth = { carrier: clamp(at(me)), teammates: [], opponents: [], keeper: null };
    for (const g of people) { if (g === me || !inside(at(g))) continue; const q = clamp(at(g)); if (g.team === me.team) truth.teammates.push(q); else if (g.role === 'goalkeeper') truth.keeper = q; else truth.opponents.push(q); }
    if (!(truth.opponents.length || truth.keeper)) { skipped++; continue; }
    // which way the carrier's side attacks, from the keeper in view; the app is taken to have been told the same (it can be set by a button)
    const away = people.some(g => g.role === 'goalkeeper' && (g.team === me.team) === (at(g)[0] > 60));
    const face = s => s && away ? V.turn(s) : s;
    const want = DS.scoreSituation(Object.assign({ threshold: 0 }, face(truth))); if (!want.options.length) { skipped++; continue; } used++;
    // which annotated person each track is on at this sample
    const who = new Map(), taken = new Set(), pairs = [];
    for (const tr of state.tracks) { const s = tr.samples.find(s => Math.abs(s.t - t) < 1e-6); if (!s) continue; const d = dets.find(d => d.p === s.p);
      for (const g of people) { const gap = Math.hypot(d.f[0] - g.box[0] - g.box[2] / 2, d.f[1] - g.box[1] - g.box[3]); if (gap < 0.35 * g.box[3] + 6) pairs.push([gap, tr, g]); } }
    for (const [, tr, g] of pairs.sort((a, b) => a[0] - b[0])) if (!who.has(tr) && !taken.has(g)) { who.set(tr, g); taken.add(g); }
    const mine = [...who].find(x => x[1] === me);
    const judge = scene => {
      scene = face(scene); if (!scene || !(scene.opponents.length || scene.keeper)) return null; const got = DS.scoreSituation(Object.assign({ threshold: 0 }, scene)); if (!got.options.length) return null;
      const a = got.options[0], b = want.options[0], sameKind = a.kind === b.kind, same = sameKind && (a.kind === 'shot' || metres(a.target, b.target) <= 4);
      // what the recommended action is worth in the annotated scene: the nearest option of the same kind there (a pass to nobody real counts as losing the ball)
      const pick = a.kind === 'shot' ? want.options.find(o => o.kind === 'shot') : want.options.filter(o => o.kind === 'pass' && metres(o.target, a.target) <= 4).sort((x, y) => metres(x.target, a.target) - metres(y.target, a.target))[0];
      const matters = b.score - (want.options[1] ? want.options[1].score : want.turnover.score) >= 5;
      return { matters, same, sameKind, regret: b.score - (pick ? pick.score : want.turnover.score), err: Math.abs(a.score - b.score) };
    };
    const carrier = mine && mine[0], app = carrier ? V.sceneAt(state, [{ t: 0, id: carrier.id }], t, null) : null; add('video as it is', judge(app));
    // people the app puts on the pitch that no annotated person is near (3 m), and annotated people it misses
    if (app) { const got = app.teammates.concat(app.opponents, app.keeper ? [app.keeper] : []), real = truth.teammates.concat(truth.opponents, truth.keeper ? [truth.keeper] : []), free = real.slice(); let extra = 0;
      for (const q of got) { let b = -1, bd = 3; free.forEach((r, i) => { const d = metres(q, r); if (d < bd) { bd = d; b = i; } }); if (b < 0) extra++; else free.splice(b, 1); }
      ghost[0] += got.length; ghost[1] += extra; ghost[2] += real.length; ghost[3] += free.length; }
    // the same with the annotated teams and keeper: what is left is detection and position
    let fixed = null;
    if (carrier) { fixed = { carrier: clamp(V.SB(carrier.samples.find(s => Math.abs(s.t - t) < 1e-6).p)), teammates: [], opponents: [], keeper: null };
      for (const tr of state.tracks) { if (tr === carrier) continue; const p = V.positionAt(tr, t); if (!p || !inside(V.SB(p))) continue; const g = who.get(tr), q = clamp(V.SB(p));
        if (!g) { const team = V.teamAt(tr, t), my = V.teamAt(carrier, t); if (!tr.gk && team !== null) (team === my ? fixed.teammates : fixed.opponents).push(q); continue; }
        if (g.team === me.team) fixed.teammates.push(q); else if (g.role === 'goalkeeper') fixed.keeper = q; else fixed.opponents.push(q); } }
    add('with correct teams', judge(fixed));
  }
  console.log('GHOST ' + ghost.join(' '));
  console.log(`${path.basename(dir)}: ${used} moments with a carrier (${skipped} skipped)`);
  for (const [name, a] of Object.entries(tally)) { const n = a.n - a.none, mean = x => n ? x.reduce((s, v) => s + v, 0) / n : 0;
    console.log(`  ${name.padEnd(20)} answered ${n}/${a.n}; same best option ${a.same}/${a.n} (${(100 * a.same / a.n).toFixed(0)}%), same kind ${a.sameKind}/${a.n}; score lost by following it: mean ${mean(a.regret).toFixed(1)} points, over 10 points ${a.regret.filter(v => v > 10).length}/${n}; shown score off by ${mean(a.err).toFixed(1)}; where one option is clearly best (5+ points): ${a.msame}/${a.mn} same, lost ${a.mn ? (a.mregret.reduce((s, v) => s + v, 0) / a.mn).toFixed(1) : '-'}`); }
  fs.appendFileSync(path.join(cacheDir, 'tally.jsonl'), JSON.stringify({ clip: path.basename(dir), tally }) + '\n');
})();
