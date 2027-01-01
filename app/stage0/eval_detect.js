// node app/stage0/eval_detect.js <split> <model.onnx> [frames per sequence]   people found by squad.analyze on data/teamset (needs f<j>.rgba made with ffmpeg; onnxruntime-node through NODE_PATH)
const fs = require('fs'), path = require('path'), ort = require('onnxruntime-node'), S = require('../static/squad.js'), P = require('../static/pitch.js');
const [split, model, per] = process.argv.slice(2), root = path.join(__dirname, '..', '..', 'data', 'teamset', split);
if (process.env.SQUAD_CFG) Object.assign(S.CFG, JSON.parse(process.env.SQUAD_CFG));
(async () => {
  const sess = await ort.InferenceSession.create(model), run = async (d, h, w) => (await sess.run({ input: new ort.Tensor('float32', d, [1, 3, h, w]) })).output.data;
  const tot = { frames: 0, gt: 0, found: 0, small: 0, smallFound: 0, extra: 0, off: 0, offTeam: 0, keeper: 0, keeperOk: 0, keeperWrong: 0, ms: [] };
  for (const seq of fs.readdirSync(root).sort()) for (const j of [0, 4]) {
    const f = path.join(root, seq, `f${j}.rgba`); if (!fs.existsSync(f)) continue;
    const img = { data: fs.readFileSync(f), w: 1920, h: 1080 }, gt = JSON.parse(fs.readFileSync(path.join(root, seq, 'labels.json')))[j], cal = P.auto(img.data, img.w, img.h);
    const t0 = Date.now(), r = await S.analyze(img, run, cal.ok ? cal : null); tot.ms.push(Date.now() - t0); tot.frames++;
    const used = new Set(), match = new Map();
    for (const g of gt.slice().sort((a, b) => b.box[3] - a.box[3])) { const a = [g.box[0] + g.box[2] / 2, g.box[1] + g.box[3]]; let best = -1, bd = 0.35 * g.box[3] + 6;
      r.players.forEach((p, i) => { const d = Math.hypot((p.box[0] + p.box[2]) / 2 - a[0], p.box[3] - a[1]); if (!used.has(i) && d < bd) { bd = d; best = i; } }); if (best >= 0) { used.add(best); match.set(g, best); } }
    for (const g of gt) { const field = g.role === 'player' || g.role === 'goalkeeper'; if (field) { tot.gt++; if (match.has(g)) tot.found++; if (g.box[3] < 90) { tot.small++; if (match.has(g)) tot.smallFound++; } }
      else if (match.has(g)) { tot.off++; if (r.players[match.get(g)].role === 'player') tot.offTeam++; } }
    tot.extra += r.players.length - used.size;
    const keepers = gt.filter(g => g.role === 'goalkeeper'), got = r.players.findIndex(p => p.role === 'gk');
    if (keepers.length) { tot.keeper++; if (got >= 0 && keepers.some(g => match.get(g) === got)) tot.keeperOk++; else if (got >= 0) tot.keeperWrong++; } else if (got >= 0) tot.keeperWrong++;
  }
  const pc = (a, b) => `${a}/${b} (${(100 * a / b).toFixed(1)}%)`;
  console.log(`${split} ${process.env.SQUAD_CFG || ''} frames ${tot.frames}: players+keepers found ${pc(tot.found, tot.gt)}, under 90 px tall ${pc(tot.smallFound, tot.small)}; extra detections ${tot.extra}; officials given a team ${pc(tot.offTeam, tot.off)}; keeper ${pc(tot.keeperOk, tot.keeper)}, wrong ${tot.keeperWrong}; median ${tot.ms.sort((a, b) => a - b)[tot.ms.length >> 1]} ms`);
})();
