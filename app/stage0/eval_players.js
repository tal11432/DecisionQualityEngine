// node app/stage0/eval_players.js <dir> <model.onnx> <out.json>  (needs onnxruntime-node reachable through NODE_PATH)
const fs = require('fs'), path = require('path'), ort = require('onnxruntime-node'), S = require('../static/squad.js'), P = require('../static/pitch.js');
const [dir, model, out] = process.argv.slice(2);
if (process.env.SQUAD_CFG) Object.assign(S.CFG, JSON.parse(process.env.SQUAD_CFG));
(async () => {
  const sess = await ort.InferenceSession.create(model), run = async (d, h, w) => (await sess.run({ input: new ort.Tensor('float32', d, [1, 3, h, w]) })).output.data;
  const tot = { frames: 0, gt: 0, found: 0, det: 0, detOk: 0, refAsPlayer: 0, ref: 0, pairs: 0, pairOk: 0, gk: 0, gkOk: 0, gkFalse: 0, ball: 0, ballOk: 0, carrier: 0, carrierOk: 0, carrierWrong: 0, relabel: 0, relabelOk: 0, ms: [] }, rows = [];
  for (const f of fs.readdirSync(dir).filter(f => f.endsWith('.rgba')).sort()) {
    const key = f.slice(0, -5), buf = fs.readFileSync(path.join(dir, f)), w = buf.readUInt32LE(0), h = buf.readUInt32LE(4), img = { data: buf.subarray(8), w, h };
    const gt = JSON.parse(fs.readFileSync(path.join(dir, key + '.json'))), t0 = Date.now(), cal = P.auto(img.data, w, h), r = await S.analyze(img, run, cal.ok ? cal : null); tot.ms.push(Date.now() - t0); tot.frames++;
    const foot = g => [g.box[0] + g.box[2] / 2, g.box[1] + g.box[3]], humans = gt.filter(g => g.role !== 'ball'), used = new Set(), match = new Map();
    for (const g of humans.slice().sort((a, b) => b.box[3] - a.box[3])) { const a = foot(g); let best = -1, bd = 0.35 * g.box[3] + 6; r.players.forEach((p, i) => { const d = Math.hypot((p.box[0] + p.box[2]) / 2 - a[0], p.box[3] - a[1]); if (!used.has(i) && d < bd) { bd = d; best = i; } }); if (best >= 0) { used.add(best); match.set(g, best); } }
    const field = humans.filter(g => g.role === 'player' || g.role === 'goalkeeper');
    tot.gt += field.length; tot.found += field.filter(g => match.has(g)).length; tot.det += r.players.length; tot.detOk += r.players.filter((p, i) => used.has(i)).length;
    for (const g of humans) if (g.role === 'referee' && match.has(g)) { tot.ref++; if (r.players[match.get(g)].role === 'player') tot.refAsPlayer++; }
    // teams: every pair of matched outfield players must agree on "same team or not"
    const m = field.filter(g => g.role === 'player' && match.has(g));
    for (let i = 0; i < m.length; i++) for (let j = i + 1; j < m.length; j++) { const a = r.players[match.get(m[i])], b = r.players[match.get(m[j])]; tot.pairs++; if (a.role === 'player' && b.role === 'player' && (a.team === b.team) === (m[i].team === m[j].team)) tot.pairOk++; }
    const ball = gt.find(g => g.role === 'ball'); const bc = ball && [ball.box[0] + ball.box[2] / 2, ball.box[1] + ball.box[3] / 2];
    if (bc) { tot.ball++; if (r.ball && Math.hypot(r.ball.pos[0] - bc[0], r.ball.pos[1] - bc[1]) < Math.max(20, ball.box[2])) tot.ballOk++; }
    // the true carrier: a player whose feet are within 0.9 of their height of the ball
    let carrier = null, cd = 0.9; if (bc) for (const g of field) { const a = foot(g), d = Math.hypot(bc[0] - a[0], (bc[1] - (a[1] - 0.08 * g.box[3])) * 1.4) / g.box[3]; if (d < cd) { cd = d; carrier = g; } }
    if (carrier) { tot.carrier++; const ok = r.carrier >= 0 && match.get(carrier) === r.carrier; if (ok) tot.carrierOk++; else if (r.carrier >= 0) tot.carrierWrong++;
      // what the user gets after pointing at the right carrier: labels of the others
      if (match.has(carrier) && carrier.role === 'player') { const lab = S.label(r, match.get(carrier)); for (const g of field) { if (g === carrier) continue; const want = g.role === 'goalkeeper' ? null : g.team === carrier.team ? 'mate' : 'opp'; if (want === null) continue; tot.relabel++; if (match.has(g) && lab[match.get(g)] === want) tot.relabelOk++; } } }
    // the goalkeeper nearest the visible goal
    const keepers = humans.filter(g => g.role === 'goalkeeper'); const got = r.players.findIndex(p => p.role === 'gk');
    if (keepers.length) { tot.gk++; if (keepers.some(g => match.get(g) === got && got >= 0)) tot.gkOk++; else if (got >= 0) tot.gkFalse++; } else if (got >= 0) tot.gkFalse++;
    rows.push({ key, calib: cal.ok, players: r.players.map(p => ({ box: p.box, team: p.team, role: p.role })), ball: r.ball && r.ball.pos, ballScore: r.ball && r.ball.score, match: carrier ? r.carrier >= 0 && match.get(carrier) === r.carrier : null, carrier: r.carrier, gtCarrier: carrier && carrier.box });
  }
  const pc = (a, b) => b ? `${a}/${b} (${(100 * a / b).toFixed(0)}%)` : '-';
  console.log(`frames ${tot.frames}; players+keepers found ${pc(tot.found, tot.gt)}; detections that are real people ${pc(tot.detOk, tot.det)}`);
  console.log(`team pairs right ${pc(tot.pairOk, tot.pairs)}; labels right given the true carrier (missed players count as wrong) ${pc(tot.relabelOk, tot.relabel)}; referees taken for players ${pc(tot.refAsPlayer, tot.ref)}`);
  console.log(`keeper found ${pc(tot.gkOk, tot.gk)}, wrong keeper marked ${tot.gkFalse}; ball found ${pc(tot.ballOk, tot.ball)}; carrier right ${pc(tot.carrierOk, tot.carrier)}, wrong ${tot.carrierWrong}, not decided ${tot.carrier - tot.carrierOk - tot.carrierWrong}`);
  console.log(`median time per frame ${tot.ms.sort((a, b) => a - b)[tot.ms.length >> 1]} ms (native runtime)`);
  fs.writeFileSync(out, JSON.stringify(rows));
})();
