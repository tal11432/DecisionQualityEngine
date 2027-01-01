/* Stage 4: a live source (camera, shared window or tab, or a file played as if live). Two loops: a fast one keeps the picture, the camera motion and the ball;
   a slow one analyses the newest frame (pitch, players, decision) as often as the machine manages. The newest decision is drawn, shifted by the camera motion since its frame. */
(function () {
  const $ = id => document.getElementById(id), vid = $('vid'), cv = $('cv'), ctx = cv.getContext('2d');
  const KEEP = 10, FAST = 80, W_MAX = 1280;
  let S = null, E = null, show = true, tool = 'ball', picked = new Set(), picking = null;
  const scr = DSScreen.create();
  window.DS_LIVE = () => ({ S, E });
  DSDetect.config.preferGpu = !window.DS_NOGPU; DSDetect.config.worker = true; DSSquad.CFG.workWidth = 900;     // fewer tiles than for a still picture: speed matters here
  const stat = t => { $('stat').textContent = t; };
  const off = document.createElement('canvas'), g = off.getContext('2d', { willReadFrequently: true });
  const grab = () => { scr.draw(g, vid, off.width, off.height); return { data: g.getImageData(0, 0, off.width, off.height).data, w: off.width, h: off.height }; };
  const now = () => performance.now() / 1000;

  const BAD_FILE = 'הדפדפן לא מצליח לנגן את המקור. אם זה קובץ, ייתכן שהקידוד לא נתמך (למשל HEVC): המירו ל-MP4 בקידוד H.264.';
  async function start(kind, file) {
    stop(); let stream = null;
    try {
      if (kind === 'camera') stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false });
      else if (kind === 'screen') stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
    } catch (e) { stat('אין גישה למקור: ' + DSDetect.why(e)); return; }
    if (stream) vid.srcObject = stream; else { vid.src = URL.createObjectURL(file); vid.loop = !!window.DS_LOOP; }
    try { await vid.play(); if (!vid.videoWidth) await new Promise((r, j) => { vid.addEventListener('loadedmetadata', r, { once: true }); vid.addEventListener('error', j, { once: true }); }); }
    catch (e) { if (stream) stream.getTracks().forEach(t => t.stop()); stat(BAD_FILE); return; }
    if (picking) { picking(); picking = null; } if (kind !== 'camera') scr.set(null); $('tv').hidden = kind === 'screen'; tvLabel(); resize();
    S = { on: true, kind, stream, t0: now(), chunks: [], rec: null, img: null, frames: 0 }; E = DSLive.create((d, h, w) => S.run(d, h, w)); E.direction = dirMode;
    $('stop').disabled = false; $('after').hidden = true; picked.clear(); table(null);
    if (stream && window.MediaRecorder) { const s = S; s.rec = new MediaRecorder(stream); s.rec.ondataavailable = e => { if (e.data.size) s.chunks.push(e.data); }; s.rec.onstop = () => save(s); s.rec.start(1000); }
    if (stream) stream.getVideoTracks()[0].addEventListener('ended', stop); else vid.onended = stop;
    fast(S); slow(S);
  }
  function stop() { if (!S || !S.on) return; S.on = false; $('stop').disabled = true; if (S.rec && S.rec.state !== 'inactive') S.rec.stop(); if (S.stream) S.stream.getTracks().forEach(t => t.stop()); vid.pause(); stat('נעצר.'); }
  function save(s) {
    if (!s.chunks.length) return; const blob = new Blob(s.chunks, { type: s.chunks[0].type || 'video/webm' });
    $('dl').href = URL.createObjectURL(blob); $('dl').download = 'recording.' + (blob.type.includes('mp4') ? 'mp4' : 'webm'); $('after').hidden = false; $('replay').hidden = true;
    const q = indexedDB.open('ds', 1); q.onupgradeneeded = () => q.result.createObjectStore('rec'); q.onsuccess = () => { const tx = q.result.transaction('rec', 'readwrite'); tx.objectStore('rec').put(blob, 'last'); tx.oncomplete = () => { $('replay').hidden = false; }; };
  }


  // ---- a television filmed by the camera: its four corners are marked once, then the straightened screen is what everything sees (screen.js)
  function resize() { if (scr.on) [off.width, off.height] = scr.size().map(v => Math.min(v, Math.round(v * W_MAX / scr.size()[0]))); else { off.width = Math.min(W_MAX, vid.videoWidth); off.height = Math.round(vid.videoHeight * off.width / vid.videoWidth); } cv.width = off.width; cv.height = off.height; }
  function tvLabel() { $('tv').textContent = scr.on ? 'בטל יישור מסך' : 'מצלמים טלוויזיה? יישרו את המסך'; }
  function restart() { resize(); E = DSLive.create((d, h, w) => S.run(d, h, w)); E.direction = dirMode; S.img = null; picked.clear(); table(null); tvLabel(); }
  function screenButton() {
    if (!S || !S.on) return;
    if (picking) { picking(); picking = null; S.hold = false; stat(''); tvLabel(); return; }
    if (scr.on) { scr.set(null); restart(); return; }
    S.hold = true; const W = cv.width; ctx.drawImage(vid, 0, 0, cv.width, cv.height); $('tv').textContent = 'בטל';
    picking = DSScreen.pick(cv, stat, pts => { picking = null; const ok = scr.set(pts.map(p => [p[0] * vid.videoWidth / W, p[1] * vid.videoHeight / cv.height])); restart(); S.hold = false; stat(ok ? 'המסך יושר. הקישו על הכדור.' : 'אלה לא נראות כמו 4 פינות של מסך. נסו שוב.'); });
  }

  // ---- fast loop: every frame that can be afforded
  function fast(s) {
    if (!s.on || s !== S) return; const began = now(); if (s.hold) return setTimeout(() => fast(s), 200); s.img = grab(); s.frames++;
    if (E.step(s.img, began - s.t0).cut) { picked.clear(); table(null); stat('חיתוך מצלמה: הסימונים אופסו. הקישו שוב על הכדור.'); }
    draw(s); setTimeout(() => fast(s), Math.max(10, FAST - (now() - began) * 1000));
  }
  // ---- slow loop: analysis of the newest frame whenever the machine is free
  const SAY = { noPitch: 'קווי המגרש לא מזוהים בפריים הזה.', notPlay: 'לא מוצג: זה לא צילום משחק רחב.', noCarrier: 'בחרו "הכדור" והקישו עליו', cut: 'אחרי חיתוך: הקישו על הכדור', ok: 'מעודכן', error: 'לא ניתן לחשב ציון לפריים הזה' };
  async function slow(s) {
    let sess;
    try { stat('טוען את מודל הזיהוי...'); sess = await DSDetect.load(stat); } catch (e) { stat('טעינת המודל נכשלה: ' + DSDetect.why(e)); return; }
    s.run = async (d, h, w) => (await sess.run({ input: new ort.Tensor('float32', d, [1, 3, h, w]) })).output.data;
    while (s.on && s === S) {
      if (!s.img || s.hold) { await new Promise(r => setTimeout(r, 100)); continue; }
      const began = now();
      try { await E.analyse(); if (!s.on || s !== S) return; E.cycle = now() - began; table(E.result); stat(`${SAY[E.status] || ''} · מחזור ניתוח ${E.cycle.toFixed(1)} שניות (${DSDetect.config.backend})`); }
      catch (e) { stat('שגיאה בניתוח: ' + String(e && e.message || e).slice(0, 140)); await new Promise(r => setTimeout(r, 1000)); }
      await new Promise(r => setTimeout(r, E.status === 'noPitch' ? 300 : 30));
    }
  }
  const key = o => o.kind + ':' + Math.round(o.target[0] / 4) + ',' + Math.round(o.target[1] / 4);
  function table(d) {
    const v = $('verdict'), tb = $('tbl'), body = tb.querySelector('tbody'); body.innerHTML = ''; $('space').textContent = '';
    if (!d) { v.textContent = 'אין המלצה כרגע (אין מחזיק כדור מזוהה).'; tb.hidden = true; return; }
    v.textContent = (d.away ? 'תוקפים לשער שמחוץ לתמונה. ' : d.known ? '' : 'כיוון ההתקפה עוד לא ידוע: מניחים שתוקפים לשער שבתמונה. ') + (d.res.options.length ? 'לחצו על שורה כדי לצייר אותה.' : d.res.zone === 'attacking' ? 'אין אפשרות מעל הסף 26.' : 'אין אפשרות שמשנה משמעותית: מחוץ לשליש ההתקפי זה רגיל.'); tb.hidden = !d.res.options.length;
    d.res.options.forEach((o, i) => { const tr = document.createElement('tr'); tr.className = picked.has(key(o)) ? 'sel' : ''; tr.innerHTML = `<td>${i + 1}</td><td>${o.kind === 'shot' ? 'בעיטה' : 'מסירה ' + o.dist_m.toFixed(0) + " מ'"}</td><td><span class="sc">${o.score}</span></td><td>${o.q.toFixed(3)}</td>`;
      tr.onclick = () => { const k = key(o); picked.has(k) ? picked.delete(k) : picked.add(k); tr.classList.toggle('sel'); }; body.appendChild(tr); });
    if (d.space && d.space.score >= 26) $('space').textContent = `מסירה לשטח (ניסיוני): ציון ${d.space.score}`;
  }
  function draw(s) {
    ctx.putImageData(new ImageData(s.img.data, s.img.w, s.img.h), 0, 0); const u = cv.width / 900, b = E.ball();
    if (b) { ctx.strokeStyle = '#ffe600'; ctx.lineWidth = 2 * u; ctx.beginPath(); ctx.arc(b.x, b.y, 9 * u, 0, 7); ctx.stroke(); }
    const o = E.overlay(now() - s.t0); if (!o || !o.from) return; const best = o.options[0];
    o.options.forEach((x, i) => { if (!((show && i === 0) || picked.has(key(x))) || !x.to) return; arrow(o.from, x.to, x.score >= 60 ? '#1d9a5b' : x.score >= 40 ? '#7aa84a' : '#d1a21c', false, (x.kind === 'shot' ? 'בעיטה ' : '') + x.score); });
    if (show && o.space && o.space.to && (!best || o.space.score > best.score)) arrow(o.from, o.space.to, '#4fe3ff', true, 'לשטח ' + o.space.score);
    ctx.fillStyle = 'rgba(0,0,0,.65)'; ctx.fillRect(8 * u, 8 * u, 150 * u, 22 * u); ctx.fillStyle = o.age > 2 ? '#ffd27a' : '#fff'; ctx.font = `${13 * u}px system-ui`; ctx.textAlign = 'left'; ctx.fillText(`לפני ${o.age.toFixed(1)} שנ'`, 16 * u, 24 * u);
  }
  function arrow(a, b, col, dash, label) {
    const u = cv.width / 900; ctx.save(); ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 3 * u; if (dash) ctx.setLineDash([9 * u, 7 * u]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.setLineDash([]);
    const g2 = Math.atan2(b[1] - a[1], b[0] - a[0]), h = 13 * u; ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.lineTo(b[0] - h * Math.cos(g2 - 0.4), b[1] - h * Math.sin(g2 - 0.4)); ctx.lineTo(b[0] - h * Math.cos(g2 + 0.4), b[1] - h * Math.sin(g2 + 0.4)); ctx.fill();
    ctx.font = `bold ${15 * u}px system-ui`; ctx.textAlign = 'center'; const w = ctx.measureText(label).width + 10 * u, mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2; ctx.fillStyle = 'rgba(0,0,0,.7)'; ctx.fillRect(mx - w / 2, my - 11 * u, w, 22 * u); ctx.fillStyle = '#fff'; ctx.fillText(label, mx, my + 5 * u); ctx.restore();
  }

  $('cam').onclick = () => start('camera'); $('screen').onclick = () => start('screen'); $('file').onchange = e => { if (e.target.files[0]) start('file', e.target.files[0]); }; $('stop').onclick = stop;
  let dirMode = 'auto'; const DIRS = { auto: 'כיוון התקפה: אוטומטי', seen: 'כיוון: לשער שבתמונה', unseen: 'כיוון: לשער שמחוץ לתמונה' };
  $('dir').onclick = () => { dirMode = dirMode === 'auto' ? 'seen' : dirMode === 'seen' ? 'unseen' : 'auto'; $('dir').textContent = DIRS[dirMode]; if (E) E.direction = dirMode; };
  $('quality').onchange = e => { DSSquad.CFG.workWidth = +e.target.value; };
  $('tv').onclick = screenButton;
  $('newmatch').onclick = () => { if (E) E.newMatch(); };
  $('toggle').onclick = () => { show = !show; $('toggle').textContent = show ? 'הסתר את האפשרות הטובה' : 'הצג את האפשרות הטובה'; };
  $('tools').addEventListener('click', e => { const b = e.target.closest('.tool'); if (!b) return; tool = b.dataset.t; document.querySelectorAll('.tool').forEach(x => x.classList.toggle('on', x === b)); });
  cv.addEventListener('pointerdown', ev => {
    if (!S || !S.on || !S.img) return; const r = cv.getBoundingClientRect(), x = (ev.clientX - r.left) * cv.width / r.width, y = (ev.clientY - r.top) * cv.height / r.height;
    if (tool === 'ball') E.tapBall(x, y); else stat(E.tapPlayer(x, y, 50 * cv.width / 900) ? 'מחזיק הכדור נקבע.' : 'לא זוהה כאן שחקן.');
  });
})();
