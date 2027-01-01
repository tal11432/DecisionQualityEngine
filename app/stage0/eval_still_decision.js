// node app/stage0/eval_still_decision.js <yolox.onnx>   (from the repository root)
// A screenshot, end to end: the picture page's calibration, player detection and team assignment on single frames, with one perfect tap on the carrier.
// Is the recommendation the one the annotated positions would give?
const fs = require('fs'), path = require('path'), { spawnSync } = require('child_process'), ort = require('onnxruntime-node');
globalThis.window = globalThis; require('../static/models.js'); delete globalThis.window;
const S = require('../static/squad.js'), P = require('../static/pitch.js'), V = require('../static/video.js'), DS = require('../static/engine.js');
const W = 1920, H = 1080, dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const metres = (a, b) => Math.hypot((a[0] - b[0]) * 105 / 120, (a[1] - b[1]) * 68 / 80), clamp = q => [Math.max(0, Math.min(120, q[0])), Math.max(0, Math.min(80, q[1]))], inside = q => q[0] > -3 && q[0] < 123 && q[1] > -3 && q[1] < 83;
(async () => {
  const sess = await ort.InferenceSession.create(process.argv[2]), run = async (d, h, w) => (await sess.run({ input: new ort.Tensor('float32', d, [1, 3, h, w]) })).output.data;
  const T = { moments: 0, noPitch: 0, unsure: 0, noCarrier: 0, noAnswer: 0, answered: 0, same: 0, over10: 0, sureAnswered: 0, sureSame: 0, sureOver10: 0, keeper: {}, people: 0, ghosts: 0, real: 0, missed: 0, wrongTeam: 0, teamed: 0 };
  for (const clip of fs.readdirSync('data/clipset').sort()) {
    const dir = path.join('data/clipset', clip), labels = JSON.parse(fs.readFileSync(path.join(dir, 'labels.json')));
    for (let k = 7; k < labels.length; k += +(process.env.EVERY || 15)) {
      const gt = labels[k].filter(g => g.pitch && g.pitch[0] !== null), ball = gt.find(g => g.role === 'ball'), people = gt.filter(g => g.role === 'player' || g.role === 'goalkeeper'); if (!ball || !people.length) continue;
      const at = (g, s) => V.SB([52.5 + s[0] * g.pitch[0], 34 + s[1] * g.pitch[1]]);
      let me = null, md = 2.0; for (const g of people) { const d = metres(at(g, [1, 1]), at(ball, [1, 1])); if (d < md) { md = d; me = g; } } if (!me) continue; T.moments++;
      const data = spawnSync('ffmpeg', ['-v', 'error', '-i', path.join(dir, String(k).padStart(5, '0') + '.jpg'), '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'], { maxBuffer: 1 << 26 }).stdout;
      const cam = P.auto(data, W, H); if (!cam.ok) { T.noPitch++; continue; } if (!cam.confident) T.unsure++;
      const foot = g => [g.box[0] + g.box[2] / 2, g.box[1] + g.box[3]], project = q => { const m = P.proj(cam.toPitch, q[0], q[1]); return [m[0], m[1]]; };
      let sign = null, best = 1e9; for (const s of [[1, 1], [-1, -1], [1, -1], [-1, 1]]) { const e = people.map(g => dist(project(foot(g)), [52.5 + s[0] * g.pitch[0], 34 + s[1] * g.pitch[1]])).sort((a, b) => a - b)[people.length >> 1]; if (e < best) { best = e; sign = s; } }
      const truth = { carrier: clamp(at(me, sign)), teammates: [], opponents: [], keeper: null };
      for (const g of people) { if (g === me || !inside(at(g, sign))) continue; const q = clamp(at(g, sign)); if (g.team === me.team) truth.teammates.push(q); else if (g.role === 'goalkeeper') truth.keeper = q; else truth.opponents.push(q); }
      if (!(truth.opponents.length || truth.keeper)) continue;
      const away = people.some(g => g.role === 'goalkeeper' && (g.team === me.team) === (at(g, sign)[0] > 60)), face = s => away ? V.turn(s) : s;
      const want = DS.scoreSituation(Object.assign({ threshold: 0 }, face(truth))); if (!want.options.length) continue;
      const r = await S.analyze({ data, w: W, h: H }, run, { toPitch: cam.toPitch, confident: !!cam.confident }, null, null);
      // the tap: the detection at the annotated carrier's feet
      let mine = null, bd = 0.35 * me.box[3] + 10; for (const p of r.players) { const d = dist(p.foot, foot(me)); if (d < bd) { bd = d; mine = p; } }
      if (!mine) { T.noCarrier++; continue; }
      const team = mine.team !== null ? mine.team : S.nearer(mine.color, r.centres), unit = p => V.SB(project(p.foot));
      const app = { carrier: clamp(unit(mine)), teammates: [], opponents: [], keeper: null }, shown = [];
      for (const p of r.players) { if (p === mine) continue; const q = unit(p); if (!inside(q)) continue; const c = clamp(q);
        if (p.role === 'gk') app.keeper = c; else if (p.team === null) continue; else (p.team === team ? app.teammates : app.opponents).push(c); shown.push([c, p.role === 'gk' ? 'gk' : p.team === team ? 'mate' : 'opp']); }
      // people: shown with nobody there, real people not shown, right side given the wrong team
      const real = [...truth.teammates.map(q => [q, 'mate']), ...truth.opponents.map(q => [q, 'opp']), ...(truth.keeper ? [[truth.keeper, 'gk']] : [])], free = real.slice();
      for (const [q, kind] of shown) { let b = -1, d = 3; free.forEach((x, i) => { const m = metres(q, x[0]); if (m < d) { d = m; b = i; } }); if (b < 0) T.ghosts++; else { T.teamed++; if ((kind === 'mate') !== (free[b][1] === 'mate')) T.wrongTeam++; free.splice(b, 1); } }
      T.people += shown.length; T.real += real.length; T.missed += free.length;
      const kp = !truth.keeper && !app.keeper ? 'none' : truth.keeper && app.keeper ? (metres(truth.keeper, app.keeper) < 3 ? 'right' : 'wrong') : truth.keeper ? 'missed' : 'invented'; T.keeper[kp] = (T.keeper[kp] || 0) + 1;
      const scene = face(app); const got = (scene.opponents.length || scene.keeper) ? DS.scoreSituation(Object.assign({ threshold: 0 }, scene)) : null; if (!got || !got.options.length) { T.noAnswer++; continue; }
      const a = got.options[0], b = want.options[0], same = a.kind === b.kind && (a.kind === 'shot' || metres(a.target, b.target) <= 4);
      const pick = a.kind === 'shot' ? want.options.find(o => o.kind === 'shot') : want.options.filter(o => o.kind === 'pass' && metres(o.target, a.target) <= 4).sort((x, y) => metres(x.target, a.target) - metres(y.target, a.target))[0];
      const lost = b.score - (pick ? pick.score : want.turnover.score) > 10; T.answered++; T.same += same; T.over10 += lost; if (cam.confident) { T.sureAnswered++; T.sureSame += same; T.sureOver10 += lost; }
      if (lost && process.env.DBG) console.log('DBG', clip, k, cam.confident, best.toFixed(1), a.kind, a.score, b.kind, b.score, 'mates', scene.teammates.length, face(truth).teammates.length, 'opps', scene.opponents.length, face(truth).opponents.length, kp, away);
    }
    console.error(clip);
  }
  console.log(JSON.stringify(T));
})();
