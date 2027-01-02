/* Stage 4 engine, with no page or DOM in it, so that the same code can later sit under another front end (for example an overlay on a broadcast).
   Feed it frames: step(img, t) for every frame that can be afforded (camera motion, cuts, ball), analyse() whenever the machine is free (pitch, players, decision).
   overlay() says what to draw on the newest frame. After a cut everything tied to the shot is dropped; with no pitch or too few players nothing is shown. */
(function (root) {
  const node = typeof module !== 'undefined' && module.exports;
  const dep = (name, file) => node ? require('./' + file) : root[name];
  const DS = dep('DS', 'engine.js'), P = dep('DSPitch', 'pitch.js'), S = dep('DSSquad', 'squad.js'), B = dep('DSBall', 'ball.js'), V = dep('DSVideo', 'video.js');
  const CFG = { cut: 24, keep: 10, minPlayers: 6, manyPlayers: 12 };

  function create(run) {
    V.CFG.hold = 4; V.CFG.maxGap = 6;     // analyses are seconds apart here, not fractions of a second
    const e = { status: 'waiting', cuts: 0, cycle: 0, result: null, direction: 'auto', match: V.newMatch() };     // match survives cuts
    let img = null, t = 0, small = null, guess = [0, 0], shift = [0, 0], shot;
    const newShot = () => { shot = { state: { tracks: [] }, cam: null, tracker: null, ball: null, balls: [], keys: [], manual: null }; e.result = null; };
    newShot();
    e.step = (frame, time) => {
      const s = B.small(frame, 8); let cut = false;
      if (small) { guess = B.cameraShift(small, s, guess); if (B.change(small, s, guess) > CFG.cut) { cut = true; e.cuts++; guess = [0, 0]; newShot(); e.status = 'cut'; } }
      shift = [shift[0] + guess[0], shift[1] + guess[1]]; small = s; img = frame; t = time;
      if (V.notPlay(frame)) { e.result = null; e.status = 'notPlay'; return { cut }; }
      if (shot.tracker) { const b = shot.tracker.step(frame); shot.ball = b;
        if (!b.lost && shot.cam) { const q = P.proj(shot.cam.toPitch, b.x - (shift[0] - shot.cam.shift[0]), b.y - (shift[1] - shot.cam.shift[1])); shot.balls.push({ t: time, p: [q[0], q[1]], lost: false }); while (shot.balls.length && shot.balls[0].t < time - CFG.keep) shot.balls.shift(); } }
      return { cut };
    };
    e.analyse = async () => {
      if (!img) return;
      if (V.notPlay(img)) { e.result = null; e.status = 'notPlay'; return; }
      const mine = shot, frame = img, at = t, moved = shift.slice();
      let cam = mine.cam ? P.track(mine.cam.toImage, frame.data, frame.w, frame.h) : null;
      let fresh = null;
      if (!cam || !cam.ok) { const a = P.auto(frame.data, frame.w, frame.h); cam = fresh = a.ok && a.confident ? a : null; }
      if (mine !== shot) return;                     // a cut happened meanwhile
      if (!cam) { e.status = 'noPitch'; e.result = null; return; }
      // a fit made from scratch is also checked against the size of the people before anything is built on it
      const check = boxes => { if (fresh) { const g = P.recheck(frame.data, frame.w, frame.h, fresh, boxes); cam = g.ok && g.confident ? g : null; } return cam && { toPitch: cam.toPitch, confident: true }; };
      const r = await S.analyze(frame, run, check, null, e.match.centres);
      if (mine !== shot) return;
      if (!cam) { e.status = 'noPitch'; e.result = null; return; }
      if (fresh && mine.cam && V.flipped(mine.cam.toPitch, cam.toPitch, frame.w, frame.h, P.proj)) { mine.state.tracks = []; mine.balls = []; mine.keys = []; mine.manual = null; }
      if (r.players.length < CFG.minPlayers || V.closeUp(r.players, frame.h)) { e.status = 'notPlay'; e.result = null; return; }
      mine.cam = { toImage: cam.toImage, toPitch: cam.toPitch, shift: moved }; mine.at = at;
      V.link(mine.state, at, r.players.map(p => { const q = P.proj(cam.toPitch, p.foot[0], p.foot[1]); return { p: [q[0], q[1]], f: p.foot, h: p.box[3] - p.box[1], down: p.down, color: p.color }; }), p => P.proj(cam.toImage, p[0], p[1]));
      for (const tr of mine.state.tracks) while (tr.samples.length > 1 && tr.samples[0].t < at - CFG.keep) { tr.samples.shift(); if (tr.colours.length > 25) tr.colours.shift(); }
      // the kits are re-estimated from what has been seen over the whole match (most recent 600 colours), keeping which is team 0
      e.match.colours = (e.match.colours || []).concat(r.players.map(p => p.color).filter(Boolean)).slice(-600);
      if (e.match.centres || r.players.length >= CFG.manyPlayers) e.match.centres = S.stableTeams(e.match.colours, e.match.centres);
      V.finalize(mine.state, S, e.match.centres);
      const side = V.goalSide(cam.toImage, P.proj);
      const now = mine.state.tracks.map(tr => [tr, tr.samples[tr.samples.length - 1]]).filter(x => x[1].t === at), gk = now.find(x => x[0].gk);
      if (e.match.centres) V.voteDefender(e.match, now.map(x => x[1]), side, gk ? gk[1].p : null, at);
      mine.side = side;
      decide(mine, at, cam, moved);
    };
    function decide(mine, at, cam, moved) {
      if (mine.balls.length) mine.keys = V.carriersFromBall(mine.state, mine.balls);
      if (mine.manual) mine.keys = V.setCarrier(mine.keys, mine.manual.t, mine.manual.id);
      const b = mine.balls.filter(x => x.t <= at + 0.2).pop(), scene = V.sceneAt(mine.state, mine.keys, at, b && at - b.t < 0.5 ? b.p : null);
      e.result = null; e.status = 'noCarrier';
      if (!scene || !(scene.opponents.length || scene.keeper)) return;
      const carrier = mine.state.tracks[V.carrierAt(mine.keys, at)], dir = V.direction(e.match, mine.side, V.teamAt(carrier, at), e.direction), used = dir.away ? V.turn(scene) : scene;
      try { e.result = { scene, away: dir.away, known: dir.known, inView: V.goalInView(cam.toImage, img.w, img.h, P.proj), res: DS.scoreSituation(Object.assign({ threshold: 26 }, used)), space: used.teammates.length ? DS.spaceSearch(used, 1)[0] || null : null, toImage: cam.toImage, shift: moved, at }; e.status = 'ok'; } catch (err) { e.result = null; e.status = 'error'; e.error = String(err && err.message || err); }
    }
    // the decision placed on the newest frame: image positions are shifted by the camera motion since the analysed frame
    e.overlay = (now) => {
      const d = e.result; if (!d) return null; const dx = shift[0] - d.shift[0], dy = shift[1] - d.shift[1];
      const at = sb => { const q = P.proj(d.toImage, sb[0] * 105 / 120, sb[1] * 68 / 80); return q[2] > 0 ? [q[0] + dx, q[1] + dy] : null; };
      const back = p => d.away ? V.flip(p) : p;     // options were computed in the attacking team's frame
      return { age: now - d.at, from: at(d.scene.carrier), options: d.res.options.map(o => Object.assign({}, o, { to: at(back(o.target)) })), space: d.space ? Object.assign({}, d.space, { to: at(back(d.space.target)) }) : null };
    };
    e.newMatch = () => { e.match = V.newMatch(); newShot(); };      // another match, or the teams changed ends
    e.ball = () => shot.ball;
    e.tapBall = (x, y) => { if (!img) return; shot.tracker = B.create(img, x, y); shot.ball = { x, y, lost: 0 }; shot.balls = []; shot.manual = null; };
    // the user says who has the ball: the nearest player of the last analysis
    e.tapPlayer = (x, y, reach) => {
      if (!shot.cam) return false; const dx = shift[0] - shot.cam.shift[0], dy = shift[1] - shot.cam.shift[1]; let best = null, bd = reach;
      for (const tr of shot.state.tracks) { const last = tr.samples[tr.samples.length - 1]; if (last.t !== shot.at) continue;     /* only the players of the last analysis */ const q = P.proj(shot.cam.toImage, last.p[0], last.p[1]), d = Math.hypot(x - q[0] - dx, y - q[1] - dy + reach * 0.4); if (d < bd) { bd = d; best = tr; } }
      if (!best) return false; shot.tracker = null; shot.ball = null; shot.balls = []; shot.keys = []; shot.manual = { t: best.samples[best.samples.length - 1].t, id: best.id }; return true;
    };
    return e;
  }
  const api = { create, CFG };
  if (node) module.exports = api; else root.DSLive = api;
})(typeof window !== 'undefined' ? window : globalThis);
