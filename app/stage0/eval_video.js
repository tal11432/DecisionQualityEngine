// node app/stage0/eval_video.js <clip dir with *.rgba frames at every 5th frame> <model.onnx>   camera and track accuracy against the annotations
const fs = require('fs'), path = require('path'), ort = require('onnxruntime-node'), S = require('../static/squad.js'), P = require('../static/pitch.js'), V = require('../static/video.js');
const [dir, model] = process.argv.slice(2);
if (process.env.SQUAD_CFG) Object.assign(S.CFG, JSON.parse(process.env.SQUAD_CFG));
(async () => {
  const sess = await ort.InferenceSession.create(model), run = async (d, h, w) => (await sess.run({ input: new ort.Tensor('float32', d, [1, 3, h, w]) })).output.data;
  const labels = JSON.parse(fs.readFileSync(path.join(dir, 'labels.json'))), files = fs.readdirSync(dir).filter(f => f.endsWith('.rgba')).sort();
  const cachePath = path.join(dir, 'dets.json'), cache = fs.existsSync(cachePath) ? JSON.parse(fs.readFileSync(cachePath)) : {}, frames = []; let gkOk = 0, gkAll = 0;
  let H = null, centres = null, sign = null, lost = 0, fulls = 0, tTrack = [], tDet = []; const state = { tracks: [] }, errs = [], ids = new Map(); let seen = 0, covered = 0, switches = 0, sameOk = 0, sameAll = 0;
  for (let n = 0; n < files.length; n++) {
    const k = +files[n].slice(0, -5), t = k / 25, buf = fs.readFileSync(path.join(dir, files[n])), img = { data: buf.subarray(8), w: buf.readUInt32LE(0), h: buf.readUInt32LE(4) };
    let t0 = Date.now(), cam = H ? P.track(H, img.data, img.w, img.h) : null;
    if (cam && cam.ok) tTrack.push(Date.now() - t0); else { const a = P.auto(img.data, img.w, img.h); fulls++; cam = a.ok && (a.confident || !H) ? a : { ok: false }; }
    if (!cam.ok) { lost++; continue; } H = cam.toImage;
    const T = cam.toPitch, project = q => { const w = T[6] * q[0] + T[7] * q[1] + T[8]; return [(T[0] * q[0] + T[1] * q[1] + T[2]) / w, (T[3] * q[0] + T[4] * q[1] + T[5]) / w]; };
    const gt = labels[k].filter(g => g.role !== 'ball' && g.pitch && g.pitch[0] !== null);
    const foot = g => [g.box[0] + g.box[2] / 2, g.box[1] + g.box[3]], toMine = (g, s) => [52.5 + s[0] * g.pitch[0], 34 + s[1] * g.pitch[1]];
    if (!sign) { let best = 1e9; for (const s of [[1, 1], [-1, -1], [1, -1], [-1, 1]]) { const e = gt.map(g => { const a = project(foot(g)), b = toMine(g, s); return Math.hypot(a[0] - b[0], a[1] - b[1]); }).sort((x, y) => x - y)[gt.length >> 1]; if (e < best) { best = e; sign = s; } } }
    const e = gt.map(g => { const a = project(foot(g)), b = toMine(g, sign); return Math.hypot(a[0] - b[0], a[1] - b[1]); }).sort((x, y) => x - y); errs.push(e[e.length >> 1]);
    if (n % (+process.env.EVERY || 2)) continue;
    const cacheKey = files[n]; let dets = cache[cacheKey];
    if (!dets) {
    t0 = Date.now(); const r = await S.analyze(img, run, { toPitch: T, confident: true }, null, centres); tDet.push(Date.now() - t0); centres = centres || r.centres;
    dets = cache[cacheKey] = r.players.map(p => ({ p: project(p.foot), f: p.foot, h: p.box[3] - p.box[1], down: p.down, color: p.color }));
    }
    const toImg = q => P.proj(cam.toImage, q[0], q[1]); V.link(state, t, dets, toImg); frames.push({ t, gt, sign, dets, toImg });
  }
  fs.writeFileSync(cachePath, JSON.stringify(cache));
  if (process.env.VIDEO_CFG) { Object.assign(V.CFG, JSON.parse(process.env.VIDEO_CFG)); state.tracks = []; for (const f of frames) V.link(state, f.t, f.dets, f.toImg); }
  V.finalize(state, S);
  let dn = 0, dok = 0;
  for (const { t, gt, sign, dets, toImg } of frames) {
    const now = [], raw = []; for (const g of gt.filter(g => g.role === 'player' || g.role === 'goalkeeper')) { seen++; const a = [g.box[0] + g.box[2] / 2, g.box[1] + g.box[3]]; let best = null, det = null, bd = 0.35 * g.box[3] + 6;
      for (const tr of state.tracks) { const s = tr.samples.find(s => Math.abs(s.t - t) < 1e-6); if (!s) continue; const dj = dets.find(d => d.p === s.p); const d = Math.hypot(dj.f[0] - a[0], dj.f[1] - a[1]); if (d < bd) { bd = d; best = tr; det = dj; } }
      if (best) { covered++; if (ids.has(g.id) && ids.get(g.id) !== best.id) switches++; ids.set(g.id, best.id); if (g.role === 'player') { now.push([g.team, { team: V.teamAt(best, t) }]); raw.push([g.team, S.nearer(det.color, state.centres)]); } else { gkAll++; if (best.gk) gkOk++; } } }
    for (let i = 0; i < raw.length; i++) for (let j = i + 1; j < raw.length; j++) { dn++; if ((raw[i][1] === raw[j][1]) === (raw[i][0] === raw[j][0])) dok++; }
    for (let i = 0; i < now.length; i++) for (let j = i + 1; j < now.length; j++) { sameAll++; if (now[i][1].team !== null && now[j][1].team !== null && (now[i][1].team === now[j][1].team) === (now[i][0] === now[j][0])) sameOk++; }
  }
  // a track picked at a sample: is it still on the same annotated player 2 s later?
  const on = (tr, f, id) => { const s = tr.samples.find(s => Math.abs(s.t - f.t) < 1e-6), g = f.gt.find(x => x.id === id); if (!s || !g) return false; const d = f.dets.find(d => d.p === s.p); return Math.hypot(d.f[0] - g.box[0] - g.box[2] / 2, d.f[1] - g.box[1] - g.box[3]) < 0.35 * g.box[3] + 6; };
  let kept = 0, picks = 0; const ahead = Math.round(2 / (frames[1].t - frames[0].t));
  for (let i = 0; i + ahead < frames.length; i++) for (const g of frames[i].gt.filter(g => g.role === 'player')) { const tr = state.tracks.find(tr => on(tr, frames[i], g.id)); if (!tr) continue; picks++; if (on(tr, frames[i + ahead], g.id)) kept++; }
  console.log(`a tapped player is still followed 2 s later: ${(100 * kept / picks).toFixed(0)}% (${picks} cases)`);
  const med = a => a.sort((x, y) => x - y)[a.length >> 1];
  console.log(`camera samples ${files.length}; followed ${files.length - lost}, lost ${lost}, full re-detections ${fulls}; position error per sample: median ${med(errs).toFixed(2)} m, worst ${errs[errs.length - 1].toFixed(2)} m`);
  console.log(`players present and tracked ${covered}/${seen} (${(100 * covered / seen).toFixed(0)}%); identity changes ${switches} over ${ids.size} players and ${frames.length} detection samples; keeper labelled ${gkOk}/${gkAll}; team pairs right ${(100 * sameOk / sameAll).toFixed(0)}% (single detections ${(100 * dok / dn).toFixed(0)}%); centres ${JSON.stringify(state.centres.map(c => c.map(Math.round)))}`);
  console.log(`median time: camera step ${med(tTrack)} ms, player detection ${tDet.length ? med(tDet) : 0} ms (native runtime)`);
})();
