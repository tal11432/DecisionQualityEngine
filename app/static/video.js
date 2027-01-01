/* Video analysis (roadmap stage 3): camera followed on the pitch lines, people detected a few times per second, linked into tracks, the carrier chosen by the user at the moments it changes.
   Assumptions of this stage: one continuous camera shot, one attack toward the visible goal. No ball detection. Pure logic, runs in the browser and in node. */
(function (root) {
  const SB = p => [p[0] * 120 / 105, p[1] * 80 / 68];
  // greedy linking in pitch metres around where each player is heading; the kit colour keeps neighbours of the other team apart
  const colourGap = (a, b) => { if (!a || !b) return 0; let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return Math.sqrt(s * 3 / a.length); };
  const median = list => list.length ? list[0].map((_, q) => { const a = list.map(c => c[q]).sort((x, y) => x - y); return a[a.length >> 1]; }) : null;
  const CFG = { hold: 0.3, maxGap: 1.6, gate: 0.9, drift: 1.6, colourWeight: 0.012 };
  /* dets: {p: pitch metres, f: foot in image pixels, h: box height in pixels, color, down}. `toImage(p)` projects into the CURRENT frame, which removes the camera motion;
     distances are measured in units of the player's height, so far and near players are treated alike (far ones jitter by metres on the pitch but only by pixels in the picture). */
  function link(state, t, dets, toImage) {
    const pairs = [];
    state.tracks.forEach((tr, i) => { const s = tr.samples, last = s[s.length - 1], dt = t - last.t; if (dt > CFG.maxGap) return;
      let vx = 0, vy = 0; if (s.length > 1) { const prev = s[Math.max(0, s.length - 3)], d = last.t - prev.t; if (d > 0) { vx = (last.p[0] - prev.p[0]) / d; vy = (last.p[1] - prev.p[1]) / d; const v = Math.hypot(vx, vy); if (v > 8) { vx *= 8 / v; vy *= 8 / v; } } }
      const still = toImage(last.p), ahead = toImage([last.p[0] + vx * dt, last.p[1] + vy * dt]), col = tr.colours.length ? median(tr.colours.slice(-5)) : null;
      dets.forEach((d, j) => { const dist = Math.min(Math.hypot(d.f[0] - ahead[0], d.f[1] - ahead[1]), Math.hypot(d.f[0] - still[0], d.f[1] - still[1]) + 0.2 * d.h) / Math.max(10, d.h);
        if (dist <= CFG.gate + CFG.drift * dt) pairs.push([dist + CFG.colourWeight * colourGap(col, d.color), i, j]); }); });
    pairs.sort((a, b) => a[0] - b[0]); const usedT = new Set(), usedD = new Set(), add = (tr, d) => { tr.samples.push({ t, p: d.p, down: d.down, color: d.color }); if (d.color) tr.colours.push(d.color); };
    for (const [, i, j] of pairs) { if (usedT.has(i) || usedD.has(j)) continue; usedT.add(i); usedD.add(j); add(state.tracks[i], dets[j]); }
    dets.forEach((d, j) => { if (usedD.has(j)) return; const tr = { id: state.tracks.length, samples: [], colours: [], team: null, gk: false }; state.tracks.push(tr); add(tr, d); });
    return state;
  }
  /* After the whole clip: the two kit colours from all detections together, one team per track, and the keeper (an odd kit that stays in front of the goal). `S` is squad.js. */
  function finalize(state, S, keepCentres) {     // keepCentres: in live use the two kits are decided once
    const all = []; for (const tr of state.tracks) all.push(...tr.colours); const step = Math.max(1, Math.floor(all.length / 110)), centres = keepCentres || S.teams(all.filter((_, i) => i % step === 0));
    let gk = null; const times = new Set(); for (const tr of state.tracks) for (const q of tr.samples) times.add(q.t);
    for (const tr of state.tracks) { tr.team = null; tr.gk = false; for (const q of tr.samples) q.team = centres && q.color ? (Math.min(colourGap(q.color, centres[0]), colourGap(q.color, centres[1])) < S.CFG.otherShirt ? S.nearer(q.color, centres) : null) : null;
      const col = median(tr.colours), gap = centres && col ? Math.min(colourGap(col, centres[0]), colourGap(col, centres[1])) : null; tr.team = gap !== null && gap < S.CFG.otherShirt ? S.nearer(col, centres) : null;
      // the keeper: in front of the goal, nearest the goal line, in a shirt that differs from both kits (the same rule as for one picture, squad.js)
      const p = median(tr.samples.map(q => q.p)), odd = gap === null ? 30 : gap;
      if (centres && p && tr.samples.length >= Math.max(3, 0.25 * times.size) && p[0] > 92 && Math.abs(p[1] - 34) < 14) { const value = 0.5 * Math.min(odd, 60) - 3 * (105 - p[0]) - Math.abs(p[1] - 34); if (!gk || value > gk.value) gk = { tr, value, odd }; } }
    if (gk && gk.odd < S.CFG.oddShirt) gk = null;
    if (gk) { gk.tr.gk = true; gk.tr.team = null; }
    state.centres = centres; return state;
  }
  /* the team of a track around time t: the vote of its kit colour within a second, so that a mix-up of two players in the linking does not last for the whole clip. The user's correction wins. */
  function teamAt(tr, t) {
    if (tr.fixed !== undefined) return tr.fixed; if (tr.gk) return null;
    let n = [0, 0], none = 0; for (const s of tr.samples) if (Math.abs(s.t - t) <= 1) { if (s.team === 0 || s.team === 1) n[s.team]++; else none++; }
    if (n[0] + n[1] === 0 || none > 2 * (n[0] + n[1])) return tr.team; return n[0] > n[1] ? 0 : n[1] > n[0] ? 1 : tr.team;
  }
  function positionAt(tr, t) {
    const s = tr.samples, H = CFG.hold; if (t < s[0].t - H || t > s[s.length - 1].t + H) return null;
    let i = 0; while (i < s.length - 1 && s[i + 1].t <= t) i++; const a = s[i], b = s[i + 1];
    if (!b || t <= a.t) return a.p; if (b.t - a.t > Math.max(1.6, 2 * H)) return t - a.t <= H ? a.p : b.t - t <= H ? b.p : null;
    const f = (t - a.t) / (b.t - a.t); return [a.p[0] + (b.p[0] - a.p[0]) * f, a.p[1] + (b.p[1] - a.p[1]) * f];
  }
  /* The mapping at time t is interpolated between the two camera samples around it, in image space. null where the camera could not be followed. */
  function imagePoint(cams, t, p, proj) {
    if (!cams.length) return null; let i = 0; while (i < cams.length - 1 && cams[i + 1].t <= t) i++; const a = cams[i], b = cams[i + 1];
    if (!a.toImage) return null; const q = proj(a.toImage, p[0], p[1]); if (q[2] <= 0) return null;
    if (!b || !b.toImage || b.cut || t <= a.t) return [q[0], q[1]]; const r = proj(b.toImage, p[0], p[1]), f = (t - a.t) / (b.t - a.t); return [q[0] + (r[0] - q[0]) * f, q[1] + (r[1] - q[1]) * f];
  }
  // carrier keyframes: [{t, id}] sorted by time; id null = nobody (ball in flight)
  const carrierAt = (keys, t) => { let id = null; for (const k of keys) { if (k.t <= t + 1e-3) id = k.id; else break; } return id; };
  function setCarrier(keys, t, id) { const out = keys.filter(k => Math.abs(k.t - t) > 0.15); out.push({ t, id }); return out.sort((a, b) => a.t - b.t); }
  /* Carrier changes implied by the ball: samples [{t, p: ball on the ground in pitch metres, lost}] in time order. A player takes the ball when he is the nearest one,
     within `take` metres, for `steady` samples in a row; nobody has it after the ball has been further than `free` metres from everyone for as long. */
  const BALL = { take: 2.0, free: 4.0, still: 1.5, steady: 3 };
  function carriersFromBall(state, samples) {
    const keys = []; let holder = null, want = null, run = 0, since = 0, takenAt = null;
    for (const s of samples) {
      if (s.lost) { run = 0; continue; }
      let id = null, best = Infinity; for (const tr of state.tracks) { if (tr.fixed === 'out' || teamAt(tr, s.t) === null) continue; const p = positionAt(tr, s.t); if (!p) continue; const d = Math.hypot(p[0] - s.p[0], p[1] - s.p[1]); if (d < best) { best = d; id = tr.id; } }
      let now = best <= BALL.take ? id : best > BALL.free ? null : holder;
      // a ball that has not moved since he took it is still his, even when his track is missed for a while
      if (now === null && holder !== null && Math.hypot(s.p[0] - takenAt[0], s.p[1] - takenAt[1]) <= BALL.still) now = holder;
      if (now === holder && keys.length) { run = 0; continue; }
      if (!keys.length) { keys.push({ t: s.t, id: now }); holder = now; takenAt = s.p; continue; }
      if (now !== want || run === 0) { want = now; run = 1; since = s.t; } else run++;
      if (run >= BALL.steady) { keys.push({ t: since, id: want }); holder = want; takenAt = s.p; run = 0; }
    }
    return keys;
  }
  // the scene at time t in the scoring engine's units, or null when there is no carrier (or he is not tracked at that moment)
  function sceneAt(state, keys, t, ballPitch) {     // ballPitch: where the ball is, used for a carrier whose own track is missing
    const id = carrierAt(keys, t); if (id === null) return null; const me = state.tracks[id], mine = me && teamAt(me, t); const at = me && (positionAt(me, t) || ballPitch || null); if (!at || mine === null || mine === undefined) return null;
    const scene = { carrier: SB(at), teammates: [], opponents: [], keeper: null }; let keeperDist = 1e9;
    for (const tr of state.tracks) { if (tr.id === id) continue; const p = positionAt(tr, t); if (!p) continue; const q = SB(p); if (q[0] < -3 || q[0] > 123 || q[1] < -3 || q[1] > 83) continue; const c = [Math.max(0, Math.min(120, q[0])), Math.max(0, Math.min(80, q[1]))];
      if (tr.gk) { const d = Math.hypot(120 - c[0], 40 - c[1]); if (d < keeperDist) { keeperDist = d; scene.keeper = c; } } else { const team = teamAt(tr, t); if (team === mine) scene.teammates.push(c); else if (team !== null) scene.opponents.push(c); } }
    scene.carrier = [Math.max(0, Math.min(120, scene.carrier[0])), Math.max(0, Math.min(80, scene.carrier[1]))];
    return scene;
  }
  /* ---- broadcast footage (roadmap stage 5) ---- */
  // what is kept for a whole match, across camera shots: the two kit colours and the evidence on which team defends which goal (positive: team 0 defends the left one)
  const newMatch = () => ({ centres: null, evidence: 0, last: -Infinity });
  // which side of the picture the goal of the current view is on
  const goalSide = (toImage, proj) => proj(toImage, 105, 34)[0] < proj(toImage, 80, 34)[0] ? 'left' : 'right';
  /* How strongly one wide view of a half says that team 0 (rather than team 1) is the one defending it: a logistic fit on annotated frames with noise added to positions and teams
     (stage0/fit_direction.py). players: [{p: pitch metres, team: 0|1|null}], keeper: pitch metres or null. null when the view says nothing. */
  const DIR_W = [-0.00061, -0.171381, 0.000406, 0.026683, 0.007344, -0.205549, -0.152814, -0.158065, -0.222951, 0.082388, -0.070453, 0.023759];
  function defendLogit(players, keeper) {
    const xs = players.map(q => q.p[0]).sort((a, b) => a - b); if (xs.length < 8 || xs[xs.length >> 1] < 72.5) return null;
    const mean = a => a.reduce((s, v) => s + v, 0) / a.length, up = a => a.sort((x, y) => x - y), med = a => a.length % 2 ? a[a.length >> 1] : (a[a.length / 2 - 1] + a[a.length / 2]) / 2;
    const sd = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
    const feats = team => { const q = players.filter(p => p.team === team).map(p => [105 - p.p[0], p.p[1] - 34, p.p]); if (q.length < 3) return null;
      const d = up(q.map(v => v[0])); let c = up(q.filter(v => Math.abs(v[1]) <= 20).map(v => v[0])); if (c.length < 2) c = d;
      const g = keeper ? up(q.map(v => Math.hypot(v[2][0] - keeper[0], v[2][1] - keeper[1]))) : null;
      return [mean(d.slice(0, 3)), mean(d), med(d), mean(c.slice(0, 3)), d[0], -d.filter(v => v < 16.5).length, sd(q.map(v => v[1])), sd(d), g ? mean(g.slice(0, 3)) : 0, g ? g[0] : 0, mean(d.slice(0, 4)), mean(d.slice(-3))]; };
    const a = feats(0), b = feats(1); return a && b ? DIR_W.reduce((s, w, i) => s + w * (a[i] - b[i]), 0) : null;
  }
  // one view adds to the evidence, at most about once a second (neighbouring frames say the same thing twice) and never more than 3 at a time
  function voteDefender(match, players, side, keeper, t) {
    if (t !== undefined && Math.abs(t - match.last) < 0.9) return;
    const z = defendLogit(players, keeper); if (z === null) return;
    if (t !== undefined) match.last = t;
    match.evidence += Math.max(-3, Math.min(3, z)) * (side === 'left' ? 1 : -1);
  }
  function defenderOf(match, side) {
    if (Math.abs(match.evidence) < 6) return null;      // on held-out annotations: decided in 29 of 35 sequences, right in 93% of those
    const leftDefender = match.evidence > 0 ? 0 : 1; return side === 'left' ? leftDefender : 1 - leftDefender;
  }
  /* Is the carrier's team attacking the goal in view? mode: 'seen' / 'unseen' set by the user, or 'auto'. Unknown counts as 'seen' (the attack the camera shows), and says so. */
  function direction(match, side, carrierTeam, mode) {
    if (mode === 'seen' || mode === 'unseen') return { away: mode === 'unseen', known: true };
    const d = defenderOf(match, side); return { away: d !== null && d === carrierTeam, known: d !== null };
  }
  // the scene seen from a team attacking the other way; the keeper in view is then the carrier's own, and the opposing keeper is out of the picture
  const flip = p => [120 - p[0], 80 - p[1]];
  const turn = scene => ({ carrier: flip(scene.carrier), teammates: scene.teammates.concat(scene.keeper ? [scene.keeper] : []).map(flip), opponents: scene.opponents.map(flip), keeper: null });
  /* A fresh full calibration can put the goal at x = 105 on the other end from the one the shot's players were stored with (centre view to penalty area): true when the
     new mapping of the picture is closer to the old one turned by 180 degrees than to the old one itself. */
  function flipped(oldToPitch, newToPitch, w, h, proj) {
    let same = 0, turned = 0; for (const [x, y] of [[0.3, 0.6], [0.5, 0.75], [0.7, 0.6]]) { const a = proj(oldToPitch, x * w, y * h), b = proj(newToPitch, x * w, y * h); same += Math.hypot(b[0] - a[0], b[1] - a[1]); turned += Math.hypot(b[0] - 105 + a[0], b[1] - 68 + a[1]); }
    return turned < 0.6 * same;
  }
  // is the attacked goal (x = 105) inside the picture? It is not in a view of the centre circle, and then "toward the goal in view" means toward the right.
  const goalInView = (toImage, w, h, proj) => { const q = proj(toImage, 105, 34); return q[2] > 0 && q[0] >= 0 && q[0] <= w && q[1] >= -0.2 * h && q[1] <= h; };
  // crowd, advertisement, studio, black: hardly any grass in the picture
  function grassShare(img) { let on = 0, all = 0; const d = img.data; for (let y = 4; y < img.h; y += 8) for (let x = 4; x < img.w; x += 8) { const p = 4 * (y * img.w + x), r = d[p], g = d[p + 1], b = d[p + 2]; all++; if (g > r * 1.03 && g > b * 1.12 && g > 40) on++; } return on / all; }
  const notPlay = img => grassShare(img) < 0.2;
  // a close-up: the people in the picture are far too big for a match view
  function closeUp(players, h) { const s = players.map(p => p.box[3] - p.box[1]).sort((a, b) => a - b); return s.length > 0 && s[s.length >> 1] > 0.3 * h; }
  const api = { flipped, goalInView, newMatch, goalSide, defendLogit, voteDefender, defenderOf, direction, turn, flip, grassShare, notPlay, closeUp, CFG, BALL, link, finalize, teamAt, carriersFromBall, positionAt, imagePoint, carrierAt, setCarrier, sceneAt, SB };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.DSVideo = api;
})(typeof window !== 'undefined' ? window : globalThis);
