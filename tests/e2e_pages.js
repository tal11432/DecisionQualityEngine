// Smoke test of the three pages in a real browser, without the detector model: they load without errors and the image page scores a situation from taps.
const { chromium } = require('playwright'); const path = require('path');
const root = 'file://' + path.resolve(__dirname, '..', 'app', 'static') + '/';
(async () => {
  const b = await chromium.launch(), p = await b.newPage(), errs = []; p.on('pageerror', e => errs.push(String(e)));
  await p.goto(root + 'index.html');
  const tap = async (tool, x, y) => { await p.click(`#tools [data-t=${tool}]`); const r = await p.locator('#cv').boundingBox(); await p.mouse.click(r.x + r.width * x, r.y + r.height * y); };
  await tap('carrier', 0.6, 0.5); await tap('mate', 0.85, 0.45); await tap('opp', 0.75, 0.6); await tap('gk', 0.97, 0.5);
  await p.waitForFunction(() => document.querySelectorAll('#tbl tbody tr').length > 0, null, { timeout: 20000 });
  const rows = await p.locator('#tbl tbody tr').count();
  // the engine's warnings are shown in Hebrew, including the one for a carrier outside the attacking third
  await tap('carrier', 0.08, 0.5); await p.waitForTimeout(700);
  const warns = await p.locator('#warns').innerText(); if (!warns.includes('אמצע המגרש') || /zone|carrier|opponent/.test(warns)) errs.push('warnings not in Hebrew: ' + warns);
  const [download] = await Promise.all([p.waitForEvent('download'), p.click('#savepic')]);
  if (!download.suggestedFilename().endsWith('.png')) errs.push('no picture saved');
  for (const page of ['video.html', 'live.html']) {
    await p.goto(root + page); await p.waitForTimeout(400);
    // an element marked hidden must not show, whatever display its class gives it
    const shown = await p.evaluate(() => [...document.querySelectorAll('[hidden]')].filter(e => e.offsetParent !== null).map(e => e.id || e.tagName));
    if (shown.length) errs.push(page + ' shows hidden elements: ' + shown);
  }
  console.log(JSON.stringify({ rows, errs })); await b.close();
})();
