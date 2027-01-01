// A file the browser cannot play and a blocked detector download must give a Hebrew explanation, not a raw error.
const { chromium } = require('playwright'); const path = require('path'), fs = require('fs'), os = require('os');
const root = 'file://' + path.resolve(__dirname, '..', 'app', 'static') + '/';
(async () => {
  const b = await chromium.launch(), p = await b.newPage(), errs = []; p.on('pageerror', e => errs.push(String(e)));
  await p.route(/^https?:/, r => r.abort());
  const bad = path.join(os.tmpdir(), 'not-a-video.mp4'); fs.writeFileSync(bad, 'this is not a video');
  const out = {};
  await p.goto(root + 'video.html'); await p.setInputFiles('#file', bad);
  await p.waitForFunction(() => /H\.264/.test(document.getElementById('stat').textContent), null, { timeout: 15000 }); out.video = true;
  await p.goto(root + 'live.html'); await p.setInputFiles('#file', bad);
  await p.waitForFunction(() => /H\.264/.test(document.getElementById('stat').textContent), null, { timeout: 15000 }); out.live = true;
  await p.goto(root + 'index.html');
  out.why = await p.evaluate(() => DSDetect.why(new Error('failed to load https://cdn.example/ort.min.js')));
  fs.unlinkSync(bad); console.log(JSON.stringify({ ...out, errs })); await b.close();
})();
