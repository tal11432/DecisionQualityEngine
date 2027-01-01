// Calibration of synthetic pictures: pitch lines drawn through a known camera; both a penalty-area view and a centre-circle view must be recovered.
const P = require('../app/static/pitch.js');
const W = 960, H = 540;
// camera on the near touchline side: position (metres), pointed at a target on the grass, focal length in pixels. World: x along the pitch, y grows toward the camera.
function camera(pos, target, f) {
  const sub = (a, b) => a.map((v, i) => v - b[i]), norm = a => a.map(v => v / Math.hypot(...a)), cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const fwd = norm(sub(target, pos)), right = norm(cross([0, 0, 1], fwd)), down = cross(right, fwd);     // y grows toward the camera, so the world is left-handed with z up
  return (x, y) => { const d = sub([x, y, 0], pos), z = d[0] * fwd[0] + d[1] * fwd[1] + d[2] * fwd[2]; return [W / 2 + f * (d[0] * right[0] + d[1] * right[1]) / z + 0, H / 2 + f * (d[0] * down[0] + d[1] * down[1] + d[2] * down[2]) / z, z]; };
}
function lines() {
  const out = [], seg = (a, b) => out.push([a, b]), arc = (cx, cy, r, a0, a1) => { for (let i = 0; i < 60; i++) { const t = a0 + (a1 - a0) * i / 60, u = a0 + (a1 - a0) * (i + 1) / 60; seg([cx + r * Math.cos(t), cy + r * Math.sin(t)], [cx + r * Math.cos(u), cy + r * Math.sin(u)]); } };
  seg([0, 0], [105, 0]); seg([0, 68], [105, 68]); seg([52.5, 0], [52.5, 68]); seg([105, 0], [105, 68]); seg([88.5, 13.84], [88.5, 54.16]); seg([88.5, 13.84], [105, 13.84]); seg([88.5, 54.16], [105, 54.16]);
  seg([99.5, 24.84], [99.5, 43.16]); seg([99.5, 24.84], [105, 24.84]); seg([99.5, 43.16], [105, 43.16]); const half = Math.acos(5.5 / 9.15); arc(94, 34, 9.15, Math.PI - half, Math.PI + half); arc(52.5, 34, 9.15, 0, 2 * Math.PI);
  return out;
}
function draw(cam) {
  const px = new Uint8ClampedArray(W * H * 4);
  for (let i = 0; i < W * H; i++) { const top = i < W * 70; px[4 * i] = top ? 90 : 60; px[4 * i + 1] = top ? 85 : 130; px[4 * i + 2] = top ? 95 : 50; px[4 * i + 3] = 255; }
  for (const [a, b] of lines()) for (let i = 0; i <= 400; i++) { const q = cam(a[0] + (b[0] - a[0]) * i / 400, a[1] + (b[1] - a[1]) * i / 400); if (q[2] <= 1) continue; const x = Math.round(q[0]), y = Math.round(q[1]);
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) if (x + dx >= 0 && x + dx < W && y + dy >= 70 && y + dy < H) px.set([235, 235, 235, 255], 4 * ((y + dy) * W + x + dx)); }
  return px;
}
// median error in metres over a grid of picture points that are on the pitch; the calibration may name the other goal (a 180 degree turn)
function error(r, cam) {
  const e = [[], []];
  for (let x = 2; x < 104; x += 4) for (let y = 2; y < 67; y += 4) { const q = cam(x, y); if (q[2] <= 1 || q[0] < 0 || q[0] >= W || q[1] < 70 || q[1] >= H) continue; const m = P.proj(r.toPitch, q[0], q[1]);
    e[0].push(Math.hypot(m[0] - x, m[1] - y)); e[1].push(Math.hypot(105 - m[0] - x, 68 - m[1] - y)); }
  return Math.min(...e.map(a => a.sort((u, v) => u - v)[a.length >> 1]));
}
const out = {};
for (const [name, cam] of [['area', camera([80, 110, 28], [90, 34, 0], 1500)], ['centre', camera([52.5, 110, 28], [52.5, 34, 0], 1300)], ['centreSide', camera([45, 108, 25], [55, 32, 0], 1250)]]) {
  const r = P.auto(draw(cam), W, H); out[name] = r.ok ? { error: +error(r, cam).toFixed(2), confident: r.confident, centre: !!r.centre } : { failed: r.reason };
}
console.log(JSON.stringify(out));
