/* The video page: sample the clip, follow the camera and the players, then play it back with the best option drawn. */
(function () {
  const $ = id => document.getElementById(id), vid = $('vid'), cv = $('cv'), ctx = cv.getContext('2d'), STEP = 0.2, DETECT_EVERY = 2;
  let A = null, tool = 'ball', show = true, picked = new Set(), memo = new Map(), busy = false, dirMode = 'auto';
  // a clip is cut into camera shots; players, carrier changes and the ball belong to one shot
  const shotAt = t => { let s = A.shots[0]; for (const x of A.shots) if (x.from <= t + 1e-6) s = x; return s; };
  const camAt = t => { let c = A.cams[0]; for (const k of A.cams) if (k.t <= t + 1e-6) c = k; return c; };
  const stat = t => { $('stat').textContent = t; };
  // while the clip is analysed or the ball followed, the video is being read frame by frame: nothing else may move it or replace it
  const lock = on => { busy = on; for (const id of ['go', 'file', 'back', 'fwd', 'scrub', 'play', 'tv', 'fine']) $(id).disabled = on || (!A && ['back', 'fwd', 'scrub', 'play'].includes(id)); };
  let ball = [];   // [{t, x, y (pixels of the analysed frame), p (pitch metres), lost}]
  const BALL_STEP = 0.08;
  // opened straight from a file the browser gives the detector one core only; the local server lets it use several
  if (location.protocol === 'file:') $('stat').textContent = 'טיפ: להרצה דרך python app/server.py הניתוח מהיר בערך פי 2.';
  const seek = t => new Promise(res => { if (Math.abs(vid.currentTime - t) < 1e-3 && vid.readyState >= 2) return res(); vid.addEventListener('seeked', () => res(), { once: true }); vid.currentTime = t; });
  /* The next frames of a clip are far cheaper to reach by playing to them than by seeking (a seek decodes again from the last key frame): play until the wanted time, pause,
     and copy the picture at once. Falls back to seeking when the browser cannot, when the jump is long, or when no frame arrives (a hidden tab). */
  function frameAt(t, g, w, h) {
    const take = () => scr.draw(g, vid, w, h), jump = () => seek(t).then(take), ahead = t - vid.currentTime;
    if (!vid.requestVideoFrameCallback || ahead <= 0.001 || ahead > 0.5 || vid.ended) return jump();
    return new Promise(res => { let done = false; const finish = p => { if (!done) { done = true; clearTimeout(timer); vid.pause(); res(p); } };
      const timer = setTimeout(() => finish(jump()), 1500);
      const frame = (now, m) => { if (done) return; if (m.mediaTime >= t - 0.021) { take(); finish(); } else vid.requestVideoFrameCallback(frame); };
      vid.requestVideoFrameCallback(frame); vid.play().catch(() => finish(jump())); });
  }
  /* a recording of a television: its four corners are marked once and every frame is straightened before it is looked at (screen.js) */
  const scr = DSScreen.create(); let picking = null;
  const tvLabel = () => { $('tv').textContent = scr.on ? 'בטל יישור מסך' : 'מצולם מטלוויזיה? יישרו את המסך'; };
  function sizeCanvas() { const [w, h] = scr.on ? scr.size() : [vid.videoWidth, vid.videoHeight]; cv.width = Math.min(1280, w); cv.height = Math.round(h * cv.width / w); }
  function forget() { A = null; ball = []; memo.clear(); picked.clear(); sizeCanvas(); tvLabel(); $('play').disabled = true; $('scrub').disabled = true; $('tbl').hidden = true; $('verdict').textContent = ''; $('space').textContent = ''; draw(); }
  $('tv').onclick = () => {
    if (busy || !vid.videoWidth) return; vid.pause();
    if (picking) { picking(); picking = null; stat(''); tvLabel(); return draw(); }
    if (scr.on) { scr.set(null); forget(); return stat('לחצו "נתח".'); }
    A = null; sizeCanvas(); draw(); $('tv').textContent = 'בטל';
    picking = DSScreen.pick(cv, stat, pts => { picking = null; const ok = scr.set(pts.map(p => [p[0] * vid.videoWidth / cv.width, p[1] * vid.videoHeight / cv.height])); forget(); stat(ok ? 'המסך יושר. לחצו "נתח".' : 'אלה לא נראות כמו 4 פינות של מסך. נסו שוב.'); });
  };
  $('file').onchange = e => { const f = e.target.files[0]; if (!f) return; if (picking) { picking(); picking = null; } scr.set(null); tvLabel(); $('tv').hidden = false; A = null; ball = []; memo.clear(); vid.onerror = () => { $('go').disabled = true; stat('הדפדפן לא מצליח לפתוח את הקובץ. ייתכן שהקידוד לא נתמך (למשל HEVC מאייפון): המירו ל-MP4 בקידוד H.264.'); }; vid.src = URL.createObjectURL(f); vid.onloadeddata = async () => { if (!isFinite(vid.duration)) { await seek(1e7); } cv.width = Math.min(1280, vid.videoWidth); cv.height = Math.round(vid.videoHeight * cv.width / vid.videoWidth); $('go').disabled = false; stat(`${vid.duration.toFixed(1)} שניות. בחרו קטע ולחצו "נתח".`); seek(Math.min(+$('from').value, vid.duration)).then(draw); }; };

  const shotOf = (shots, t) => { let s = shots[0]; for (const x of shots) if (x.from <= t + 1e-6) s = x; return s; };
  async function analyse() {
    const from = Math.max(0, Math.min(+$('from').value, vid.duration - 0.5)), len = Math.max(1, Math.min(30, +$('len').value || 10)), to = Math.min(vid.duration - 0.05, from + len);
    A = null; lock(true); vid.pause(); const bar = $('prog'); bar.hidden = false; ball = []; memo.clear(); picked.clear();
    try {
      stat('טוען את מודל הזיהוי...'); let sess = null, tile = [416, 544], fell = '';
      if ($('fine').checked) try { sess = await DSDetect.loadAccurate(stat); tile = DSDetect.accurateTile; } catch (e) { console.warn('accurate model failed', e); fell = ' (הזיהוי המדויק לא נטען; נעשה שימוש ברגיל.)'; }
      if (!sess) sess = await DSDetect.load(stat);
      DSSquad.CFG.tile = tile; const run = async (d, h, w) => (await sess.run({ [sess.inputNames[0]]: new ort.Tensor('float32', d, [1, 3, h, w]) }))[sess.outputNames[0]].data;
      const [sw, sh] = scr.on ? scr.size() : [vid.videoWidth, vid.videoHeight], W = Math.min(1920, sw), H = Math.round(sh * W / sw), off = document.createElement('canvas'); off.width = W; off.height = H; const g = off.getContext('2d', { willReadFrequently: true });
      const cams = [], shots = [], match = DSVideo.newMatch(), n = Math.floor((to - from) / STEP) + 1, began = Date.now(); let prev = null, prevToPitch = null, small = null, guess = [0, 0], shot = null;
      const newShot = t => { prev = null; shot = { from: t, state: { tracks: [] }, keys: [] }; shots.push(shot); };
      for (let i = 0; i < n; i++) {
        const t = from + i * STEP; await seek(t); scr.draw(g, vid, W, H); const px = g.getImageData(0, 0, W, H).data, img = { data: px, w: W, h: H };
        const s = DSBall.small(img, 8); let cut = false; if (small) { guess = DSBall.cameraShift(small, s, guess); cut = DSBall.change(small, s, guess) > DSLive.CFG.cut; } small = s;
        if (cut || !shot) { newShot(t); guess = [0, 0]; }
        let cam = null, fresh = null; if (!DSVideo.notPlay(img)) { cam = prev ? DSPitch.track(prev, px, W, H) : null; if (!cam || !cam.ok) { const a = DSPitch.auto(px, W, H); cam = fresh = a.ok && a.confident ? a : null; } }     // an unsure fit gives confident-looking nonsense: better none
        let r = null;
        if (cam && (fresh || i % DETECT_EVERY === 0)) {
          // a fit made from scratch is also checked against the size of the people before anything is built on it
          const check = boxes => { if (fresh) { const again = DSPitch.recheck(px, W, H, fresh, boxes); cam = again.ok && again.confident ? again : null; } return cam && { toPitch: cam.toPitch, confident: true }; };
          r = await DSSquad.analyze(img, run, check, null, null);
        }
        if (fresh && cam && prevToPitch && DSVideo.flipped(prevToPitch, cam.toPitch, W, H, DSPitch.proj)) { newShot(t); prev = null; }
        const entry = { t, cut, toImage: cam ? cam.toImage : null, toPitch: cam ? cam.toPitch : null }; cams.push(entry); prev = cam ? cam.toImage : prev; prevToPitch = cam ? cam.toPitch : cut || shot.from === t ? null : prevToPitch;
        if (cam && r && i % DETECT_EVERY === 0) {
          if (DSVideo.closeUp(r.players, H)) { entry.toImage = entry.toPitch = null; }
          else { const toM = p => { const q = DSPitch.proj(cam.toPitch, p[0], p[1]); return [q[0], q[1]]; };
            DSVideo.link(shot.state, t, r.players.map(p => ({ p: toM(p.foot), f: p.foot, h: p.box[3] - p.box[1], down: p.down, color: p.color })), p => DSPitch.proj(cam.toImage, p[0], p[1])); }
        }
        bar.value = (i + 1) / n; const left = (Date.now() - began) / (i + 1) * (n - i - 1) / 1000; stat(`מנתח ${i + 1}/${n}... נותרו בערך ${Math.ceil(left)} שניות`); await new Promise(r => setTimeout(r, 0));
      }
      if (!cams.some(c => c.toImage)) throw new Error('קווי המגרש לא זוהו באף פריים בקטע');
      // the two kits from everything seen in the clip, teams per shot, then the votes
      match.centres = DSSquad.stableTeams(shots.map(sh => sh.state.tracks.map(tr => tr.colours).flat()).flat(), null);
      // votes on who defends which goal
      for (const sh of shots) { DSVideo.finalize(sh.state, DSSquad, match.centres);
        for (const c of cams) { if (!c.toImage || shotOf(shots, c.t) !== sh) continue; const now = []; let gk = null; for (const tr of sh.state.tracks) { const q = tr.samples.find(q => Math.abs(q.t - c.t) < 1e-6); if (q) { now.push(q); if (tr.gk) gk = q.p; } } DSVideo.voteDefender(match, now, DSVideo.goalSide(c.toImage, DSPitch.proj), gk, c.t); } }
      A = { from, to, cams, shots, match, k: cv.width / W, W, H };
      const lost = cams.filter(c => !c.toImage).length;
      let found = false; try { found = await findBall(bar); } catch (e) { ball = []; console.warn('ball search failed', e && e.stack || e); }      // without it the user taps the ball, as before
      memo.clear(); $('scrub').min = from; $('scrub').max = to; $('scrub').disabled = false; $('play').disabled = false; await seek(from);
      stat(`הניתוח הסתיים${shots.length > 1 ? ` (${shots.length} שוטים)` : ''}. ${found ? 'הכדור זוהה אוטומטית (נכון ב-6 עד 7 מכל 10 פריימים): אם העיגול הצהוב לא על הכדור, עצרו שם והקישו עליו.' : 'בחרו "הכדור" והקישו עליו.'}${lost ? ` ב-${lost} דגימות מתוך ${n} המגרש לא זוהה.` : ''}${fell}`);
    } catch (e) { stat('הניתוח נכשל: ' + (/קווי המגרש/.test(e && e.message) ? e.message + '. צריך צילום רחב שרואים בו קווים, למשל את רחבת ה-16.' : DSDetect.why(e))); }
    lock(false); bar.hidden = true; draw();
  }
  $('go').onclick = analyse;
  // the larger model by default on a computer, not on a phone (download and memory)
  $('fine').checked = !matchMedia('(pointer:coarse)').matches;

  const camBefore = t => { let c = A.cams[0]; for (const k of A.cams) if (k.t <= t + 1e-6) c = k; return c; };
  const sample = (t, q, lost) => { const c = camBefore(t), m = c.toPitch && DSPitch.proj(c.toPitch, q.x, q.y); return { t, x: q.x, y: q.y, p: m ? [m[0], m[1]] : [0, 0], lost: lost || !m }; };
  const ballReader = async () => {
    const off = document.createElement('canvas'); off.width = A.W; off.height = A.H; const g = off.getContext('2d', { willReadFrequently: true });
    const grab = async t => { await frameAt(t, g, A.W, A.H); return { data: g.getImageData(0, 0, A.W, A.H).data, w: A.W, h: A.H }; };
    const net = await DSDetect.ballNet().catch(() => null);
    const heat = async img => { if (!net) return null; const input = DSBall.netInput(img), o = await net.run({ x: new window.ort.Tensor('float32', input.data, [1, 9, input.h, input.w]) }); return DSBall.heatMap(o.heat.data, input, img); };
    return { net, grab, heat };
  };
  /* Find the ball by itself in every shot (ball.js bestPath); a later tap replaces it from that moment. Right on about 70% of frames (stage0/ball_test_results.txt). */
  async function findBall(bar) {
    const { net, grab, heat } = await ballReader(); if (!net) return false;
    for (const [i, shot] of A.shots.entries()) {
      const end = A.shots[i + 1] ? A.shots[i + 1].from - STEP : A.to, n = Math.floor((end - shot.from) / BALL_STEP) + 1, frames = []; let prev = null, shift = [0, 0];
      for (let k = 0; k < n; k++) {
        const img = await grab(shot.from + k * BALL_STEP), s = DSBall.small(img, 8); if (prev) shift = DSBall.cameraShift(prev, s, shift); prev = s;
        frames.push({ c: DSBall.peaks(await heat(img)), shift }); bar.value = (k + 1) / n; if (k % 5 === 0) { stat(`מחפש את הכדור ${k + 1}/${n}${A.shots.length > 1 ? ` (שוט ${i + 1}/${A.shots.length})` : ''}...`); await new Promise(r => setTimeout(r, 0)); }
      }
      const track = DSBall.bestPath(frames).map((q, k) => q && sample(shot.from + k * BALL_STEP, q, q.p === 0)).filter(Boolean);
      ball = ball.concat(track); shot.keys = DSVideo.carriersFromBall(shot.state, track);
    }
    return ball.length > 0;
  }

  // follow the ball from the tapped point to the end of the segment; carrier changes after that moment are derived from it
  async function followBall(t0, x, y) {
    lock(true); vid.pause(); const bar = $('prog'); bar.hidden = false;
    try {
      const { net, grab, heat } = await ballReader();
      const shot = shotAt(t0), next = A.shots[A.shots.indexOf(shot) + 1], end = next ? next.from - STEP : A.to;     // the ball is followed to the end of the shot
      const tr = DSBall.create(await grab(t0), x, y), n = Math.max(1, Math.floor((end - t0) / BALL_STEP)); let done = 0;
      for (let i = 1; i <= n; i++) { const img = await grab(t0 + i * BALL_STEP); tr.step(img, await heat(img)); done = i; bar.value = i / n; if (i % 5 === 0) { stat(`עוקב אחרי הכדור ${i}/${n}...`); await new Promise(r => setTimeout(r, 0)); } }
      const track = tr.path().map((q, i) => sample(t0 + i * BALL_STEP, q, q.lost > 0));
      ball = ball.filter(b => b.t < t0 - 1e-6 || b.t > end + 1e-6).concat(track).sort((a, b) => a.t - b.t);
      const auto = DSVideo.carriersFromBall(shot.state, track);
      shot.keys = shot.keys.filter(k => k.t < t0 - 1e-6).concat(auto); memo.clear(); shown = undefined; await seek(t0);
      stat('מחזיק הכדור נקבע לפי הכדור. אם הסימון הצהוב על הכדור סוטה, עצרו שם והקישו על הכדור שוב.');
    } catch (e) { stat('מעקב הכדור נכשל: ' + DSDetect.why(e)); }
    lock(false); bar.hidden = true; draw();
  }
  function ballAt(t) { let best = null; for (const b of ball) if (Math.abs(b.t - t) <= BALL_STEP && (!best || Math.abs(b.t - t) < Math.abs(best.t - t))) best = b; return best; }

  // image point (canvas pixels) of a pitch position at time t
  const at = (t, p) => { const q = DSVideo.imagePoint(A.cams, t, p, DSPitch.proj); return q && [q[0] * A.k, q[1] * A.k]; };
  const metres = sb => [sb[0] * 105 / 120, sb[1] * 68 / 80];
  // the decision at time t (computed once per sample time and correction state), in the attacking team's frame; `back` returns a target to the picture's frame
  function decide(t) {
    const s = Math.round((t - A.from) / STEP) * STEP + A.from, k = s.toFixed(2);
    if (!memo.has(k)) { const b = ballAt(s), sh = shotAt(s), cam = camAt(s), scene = cam.toImage && DSVideo.sceneAt(sh.state, sh.keys, s, b && !b.lost ? b.p : null); let out = null;
      if (scene && (scene.opponents.length || scene.keeper)) { const me = sh.state.tracks[DSVideo.carrierAt(sh.keys, s)], dir = DSVideo.direction(A.match, DSVideo.goalSide(cam.toImage, DSPitch.proj), DSVideo.teamAt(me, s), dirMode), used = dir.away ? DSVideo.turn(scene) : scene;
        try { const res = DS.scoreSituation(Object.assign({ threshold: 26 }, used)); const space = used.teammates.length ? DS.spaceSearch(used, 1)[0] || null : null; out = { scene, res, space, away: dir.away, known: dir.known, inView: DSVideo.goalInView(cam.toImage, A.W, A.H, DSPitch.proj), back: p => dir.away ? DSVideo.flip(p) : p }; } catch (e) { out = { error: e.message }; } }
      memo.set(k, out); }
    return memo.get(k);
  }
  const key = o => o.kind + ':' + Math.round(o.target[0] / 4) + ',' + Math.round(o.target[1] / 4);
  function arrow(a, b, col, dash, label) {
    const u = cv.width / 900; ctx.save(); ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 3 * u; if (dash) ctx.setLineDash([9 * u, 7 * u]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.setLineDash([]);
    const g = Math.atan2(b[1] - a[1], b[0] - a[0]), h = 13 * u; ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.lineTo(b[0] - h * Math.cos(g - 0.4), b[1] - h * Math.sin(g - 0.4)); ctx.lineTo(b[0] - h * Math.cos(g + 0.4), b[1] - h * Math.sin(g + 0.4)); ctx.fill();
    ctx.font = `bold ${15 * u}px system-ui`; ctx.textAlign = 'center'; const w = ctx.measureText(label).width + 10 * u, mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2; ctx.fillStyle = 'rgba(0,0,0,.7)'; ctx.fillRect(mx - w / 2, my - 11 * u, w, 22 * u); ctx.fillStyle = '#fff'; ctx.fillText(label, mx, my + 5 * u); ctx.restore();
  }
  function draw() {
    if (!vid.videoWidth) return; scr.draw(ctx, vid, cv.width, cv.height); const t = vid.currentTime; $('clock').textContent = t.toFixed(1) + ' ש\''; if (!A) return;
    $('scrub').value = t; const u = cv.width / 900, paused = vid.paused, shot = shotAt(t), carrier = DSVideo.carrierAt(shot.keys, t);
    for (const tr of camAt(t).toImage ? shot.state.tracks : []) { const p = DSVideo.positionAt(tr, t); if (!p || tr.fixed === 'out') continue; const q = at(t, p); if (!q) continue; const team = DSVideo.teamAt(tr, t), me = carrier !== null && shot.state.tracks[carrier], mine = me ? DSVideo.teamAt(me, t) : null;
      const col = tr.id === carrier ? '#e8b400' : tr.gk ? '#7b2d8b' : team === null ? '#bbbbbb' : mine === null ? (team === 0 ? '#4fe3ff' : '#ff7bd5') : team === mine ? '#2457b3' : '#c0392b';
      if (paused || tr.id === carrier) { ctx.strokeStyle = col; ctx.lineWidth = 3 * u; ctx.beginPath(); ctx.ellipse(q[0], q[1], 12 * u, 6 * u, 0, 0, 7); ctx.stroke(); } }
    const bp = ballAt(t); if (bp) { ctx.strokeStyle = '#ffe600'; ctx.lineWidth = 2 * u; if (bp.lost) ctx.setLineDash([4 * u, 4 * u]); ctx.beginPath(); ctx.arc(bp.x * A.k, bp.y * A.k, 9 * u, 0, 7); ctx.stroke(); ctx.setLineDash([]); }
    const d = decide(t);
    if (d && d.res && paused) d.res.options.forEach((o, i) => { if (o.kind === 'shot') return; const q = at(t, metres(d.back(o.target))); if (!q) return; const x = q[0] - 13 * u, y = q[1] - 10 * u;     // the same numbers as the table rows
      ctx.fillStyle = 'rgba(0,0,0,.75)'; ctx.beginPath(); ctx.arc(x, y, 9 * u, 0, 7); ctx.fill(); ctx.fillStyle = '#fff'; ctx.font = `bold ${12 * u}px system-ui`; ctx.textAlign = 'center'; ctx.fillText(i + 1, x, y + 4 * u); ctx.textAlign = 'start'; });
    if (d && d.res) { const from = at(t, metres(d.scene.carrier));
      d.res.options.forEach((o, i) => { if (!((show && i === 0) || (paused && picked.has(key(o))))) return; const to = at(t, metres(d.back(o.target))); if (from && to) arrow(from, to, o.score >= 60 ? '#1d9a5b' : o.score >= 40 ? '#7aa84a' : '#d1a21c', false, (o.kind === 'shot' ? 'בעיטה ' : '') + o.score); });
      const s = d.space, best = d.res.options[0]; if (show && s && (!best || s.score > best.score)) { const to = at(t, metres(d.back(s.target))); if (from && to) arrow(from, to, '#4fe3ff', true, 'לשטח ' + s.score); } }
    if (paused) table(d);
  }
  let shown;     // undefined: nothing written yet (a missing decision, null, must still be written)
  function table(d) {
    if (shown !== undefined && d === shown) return; shown = d; const v = $('verdict'), sp = $('space'), tb = $('tbl'), body = tb.querySelector('tbody'); body.innerHTML = ''; sp.textContent = '';
    if (!d) { v.textContent = DSVideo.carrierAt(shotAt(vid.currentTime).keys, vid.currentTime) === null ? 'אין מחזיק כדור ברגע הזה. עצרו והקישו עליו.' : 'המעקב אחרי מחזיק הכדור אבד כאן. הקישו עליו שוב.'; tb.hidden = true; return; }
    if (d.error) { v.textContent = 'לא ניתן לחשב כאן: ' + d.error; tb.hidden = true; return; }
    const way = d.away ? 'תוקפים לשער שמחוץ לתמונה. ' : d.known ? '' : d.inView ? 'כיוון ההתקפה לא ידוע: מניחים שתוקפים לשער שבתמונה. ' : 'אין שער בתמונה וכיוון ההתקפה לא ידוע: מניחים שתוקפים ימינה (אפשר לשנות בכפתור). ';
    v.textContent = way + (d.res.options.length ? `${d.res.options.length} אפשרויות מעל הסף 26. לחצו על שורה כדי לצייר אותה.` : (d.res.zone === 'attacking' ? 'אין אפשרות מעל הסף 26.' : 'אין אפשרות שמשנה משמעותית: מחוץ לשליש ההתקפי זה רגיל, כל הציונים קרובים ל-25.')); tb.hidden = !d.res.options.length;
    d.res.options.forEach((o, i) => { const tr = document.createElement('tr'); tr.className = picked.has(key(o)) ? 'sel' : ''; tr.innerHTML = `<td>${i + 1}</td><td>${o.kind === 'shot' ? 'בעיטה' : 'מסירה ' + o.dist_m.toFixed(0) + " מ'"}</td><td><span class="sc">${o.score}</span></td><td>${o.q.toFixed(3)}</td>`;
      tr.onclick = () => { const k = key(o); picked.has(k) ? picked.delete(k) : picked.add(k); tr.classList.toggle('sel'); draw(); }; body.appendChild(tr); });
    if (d.space && d.space.score >= 26) sp.textContent = `מסירה לשטח (ניסיוני): ציון ${d.space.score}, סיכוי לקבל ${Math.round(d.space.p * 100)}%`;
  }
  function loop() { if (!vid.paused && !busy) { if (A && vid.currentTime >= A.to) vid.pause(); draw(); requestAnimationFrame(loop); } }
  vid.addEventListener('play', () => { if (busy) return; $('play').textContent = '⏸ עצור'; loop(); }); vid.addEventListener('pause', () => { if (busy) return; $('play').textContent = '▶ נגן'; shown = undefined; draw(); }); vid.addEventListener('seeked', () => { if (!busy) draw(); });
  $('play').onclick = () => { if (!A) return; if (vid.paused) { if (vid.currentTime >= A.to - 0.1 || vid.currentTime < A.from) vid.currentTime = A.from; vid.play(); } else vid.pause(); };
  const step = d => { if (!A) return; vid.pause(); vid.currentTime = Math.max(A.from, Math.min(A.to, vid.currentTime + d)); };
  $('back').onclick = () => step(-0.4); $('fwd').onclick = () => step(0.4); $('scrub').oninput = e => { vid.pause(); vid.currentTime = +e.target.value; };
  $('toggle').onclick = () => { show = !show; $('toggle').textContent = show ? 'הסתר את האפשרות הטובה' : 'הצג את האפשרות הטובה'; draw(); };
  document.addEventListener('keydown', e => { if (e.key === ' ' && A && !busy) { e.preventDefault(); $('play').click(); } });
  $('tools').addEventListener('click', e => { const b = e.target.closest('.tool'); if (!b) return; tool = b.dataset.t; document.querySelectorAll('.tool').forEach(x => x.classList.toggle('on', x === b)); });
  const changed = () => { memo.clear(); shown = undefined; draw(); };
  $('save').onclick = () => { if (!vid.videoWidth) return; cv.toBlob(b => { const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = `decision-${vid.currentTime.toFixed(1)}s.png`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }); };
  $('nobody').onclick = () => { if (!A) return; const sh = shotAt(vid.currentTime); sh.keys = DSVideo.setCarrier(sh.keys, vid.currentTime, null); changed(); };
  const DIRS = { auto: 'כיוון התקפה: אוטומטי', seen: 'כיוון: לשער שבתמונה', unseen: 'כיוון: לשער שמחוץ לתמונה' };
  $('dir').onclick = () => { dirMode = dirMode === 'auto' ? 'seen' : dirMode === 'seen' ? 'unseen' : 'auto'; $('dir').textContent = DIRS[dirMode]; if (A) changed(); };
  cv.addEventListener('pointerdown', e => {
    if (!A || busy) return; if (!vid.paused) { vid.pause(); return; }
    const r = cv.getBoundingClientRect(), c = [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height], t = vid.currentTime, reach = 45 * cv.width / 900; let best = null, bd = reach;
    if (tool === 'ball') { followBall(t, c[0] / A.k, c[1] / A.k); return; }
    const shot = shotAt(t); for (const tr of shot.state.tracks) { const p = DSVideo.positionAt(tr, t); const q = p && at(t, p); if (!q) continue; const d = Math.hypot(c[0] - q[0], (c[1] - (q[1] - reach * 0.4)) * 0.8); if (d < bd) { bd = d; best = tr; } }
    if (!best) { stat('לא זוהה כאן שחקן.'); return; }
    if (tool === 'carrier') { if (DSVideo.teamAt(best, t) === null && A.match.centres) { const col = best.samples.map(s => s.color).filter(Boolean).pop(); if (col) best.fixed = DSSquad.nearer(col, A.match.centres); } shot.keys = DSVideo.setCarrier(shot.keys, shot.keys.length ? t : shot.from, best.id); stat('מחזיק הכדור נקבע. נגנו, ובכל מסירה הקישו על המקבל.'); }
    else if (tool === 'gk') { shot.state.tracks.forEach(x => { if (x.gk) x.gk = false; }); best.gk = true; delete best.fixed; }
    else if (tool === 'out') { best.fixed = 'out'; best.gk = false; }
    else { const id = DSVideo.carrierAt(shot.keys, t), me = id !== null ? shot.state.tracks[id] : null; if (!me) { stat('קבעו קודם את מחזיק הכדור.'); return; } const mine = DSVideo.teamAt(me, t); best.gk = false; best.fixed = tool === 'mate' ? mine : 1 - mine; }
    changed(); });
  // a recording handed over by the live page
  if (location.hash === '#recording') { const q = indexedDB.open('ds', 1); q.onupgradeneeded = () => q.result.createObjectStore('rec'); q.onsuccess = () => { const r = q.result.transaction('rec').objectStore('rec').get('last'); r.onsuccess = () => { if (!r.result) { stat('לא נמצאה הקלטה שמורה.'); return; } const dt = new DataTransfer(); dt.items.add(new File([r.result], 'recording', { type: r.result.type })); $('file').files = dt.files; $('file').dispatchEvent(new Event('change')); }; }; }
  window.DSVideoPage = { state: () => A, keys: () => A ? A.shots.map(s => s.keys).flat() : [], ball: () => ball, decide: t => decide(t) };
})();
