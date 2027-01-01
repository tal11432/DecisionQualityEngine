const assert = require('assert'), S = require('../app/static/screen.js');
const quad = [[300, 180], [1610, 190], [1620, 915], [310, 905]];
for (const order of [[2, 0, 3, 1], [3, 2, 1, 0], [0, 1, 2, 3]]) assert.deepStrictEqual(S.order(order.map(i => quad[i])), quad);
assert.strictEqual(S.order([[0, 0], [100, 100], [200, 200], [300, 300]]), null);          // on one line
assert.strictEqual(S.order([[0, 0], [500, 0], [250, 100], [250, 400]]), null);            // one corner inside the others
assert.strictEqual(S.order(quad.slice(0, 3)), null);
// a picture with a colour ramp: after straightening, each output pixel shows the source pixel the homography points at
const sw = 400, sh = 300, src = new Uint8ClampedArray(sw * sh * 4);
for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) src.set([x / 2, y / 2, 50, 255], (y * sw + x) * 4);
const q = [[50, 40], [350, 60], [340, 260], [60, 240]], W = 160, H = 90, out = S.warper(q, sw, sh, W, H)(src), h = S.homography([[0, 0], [W, 0], [W, H], [0, H]], q);
for (const [x, y] of [[0, 0], [80, 45], [159, 89], [10, 70]]) { const [u, v] = S.apply(h, x + 0.5, y + 0.5), o = (y * W + x) * 4; assert(Math.abs(out[o] - (u - 0.5) / 2) <= 1.5 && Math.abs(out[o + 1] - (v - 0.5) / 2) <= 1.5 && out[o + 2] === 50, `${x},${y}`); }
console.log('screen ok');
