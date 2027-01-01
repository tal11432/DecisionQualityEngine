"""Video tracking logic (app/static/video.js), run in node."""
import json, os, shutil, subprocess
import pytest

STATIC = os.path.join(os.path.dirname(__file__), "..", "app", "static")

@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_link_carrier_and_scene():
    js = """
    const V = require(process.argv[1] + '/video.js'), S = require(process.argv[1] + '/squad.js');
    const red = [45, 50, 30], white = [90, 0, 0], state = { tracks: [] }, img = p => [p[0] * 10, p[1] * 10];
    for (let i = 0; i < 6; i++) { const t = i * 0.4, move = [[70 + i, 30, red], [80, 40, red], [85, 30, white], [90, 44, white]];
      V.link(state, t, move.map(([x, y, c]) => ({ p: [x, y], f: img([x, y]), h: 70, color: c })), img); }
    V.finalize(state, S);
    let keys = V.setCarrier([], 0, 0); keys = V.setCarrier(keys, 1.0, null);
    const scene = V.sceneAt(state, keys, 0.6);
    console.log(JSON.stringify({ n: state.tracks.length, mates: scene.teammates.length, opps: scene.opponents.length, x: scene.carrier[0], gone: V.sceneAt(state, keys, 1.4), late: V.positionAt(state.tracks[0], 5) }));
    """
    r = json.loads(subprocess.run(["node", "-e", js, STATIC], capture_output=True, text=True, check=True).stdout)
    assert (r["n"], r["mates"], r["opps"]) == (4, 1, 2)
    assert abs(r["x"] - 71.5 * 120 / 105) < 0.1 and r["gone"] is None and r["late"] is None

@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_ball_tracker_and_carrier_from_ball():
    js = """
    const B = require(process.argv[1] + '/ball.js'), V = require(process.argv[1] + '/video.js');
    const W = 400, H = 240;
    const frame = i => { const d = new Uint8ClampedArray(W * H * 4); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const p = 4 * (y * W + x), n = (x * 7 + y * 13) % 23; d[p] = 40 + n; d[p + 1] = 120 + n; d[p + 2] = 40; d[p + 3] = 255; }
      const bx = 100 + 8 * i; for (let y = -4; y <= 4; y++) for (let x = -4; x <= 4; x++) if (x * x + y * y <= 16) { const p = 4 * ((120 + y) * W + bx + x); d[p] = d[p + 1] = d[p + 2] = 240; } return { data: d, w: W, h: H }; };
    const tr = B.create(frame(0), 100, 120); let last; for (let i = 1; i < 20; i++) last = tr.step(frame(i));
    const track = (id, x) => ({ id, team: id % 2, gk: false, colours: [], samples: [0, 1, 2, 3].map(t => ({ t, p: [x, 30], team: id % 2 })) });
    const balls = []; for (let t = 0; t <= 3.001; t += 0.1) balls.push({ t, p: [t < 1 ? 50 : t < 2 ? 55 : 60, 30], lost: false });
    console.log(JSON.stringify({ x: last.x, y: last.y, path: tr.path().length, keys: V.carriersFromBall({ tracks: [track(0, 50), track(1, 60)] }, balls).map(k => k.id) }));
    """
    r = json.loads(subprocess.run(["node", "-e", js, STATIC], capture_output=True, text=True, check=True).stdout)
    assert abs(r["x"] - 252) < 4 and abs(r["y"] - 120) < 4 and r["path"] == 20
    assert r["keys"] == [0, None, 1]

@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_attack_direction_and_non_play():
    js = """
    const V = require(process.argv[1] + '/video.js');
    const m = V.newMatch(), pl = (x, team) => ({ p: [x, 30], team });
    const frame = [pl(103, 1), pl(100, 1), pl(96, 1), pl(90, 1), pl(92, 0), pl(88, 0), pl(85, 0), pl(80, 0)];
    for (let i = 0; i < 6; i++) V.voteDefender(m, frame, 'right', null, i);
    const scene = { carrier: [100, 20], teammates: [[90, 40]], opponents: [[70, 40]], keeper: [119, 40] }, away = V.turn(scene);
    const img = (r, g, b) => { const d = new Uint8ClampedArray(64 * 64 * 4); for (let i = 0; i < 64 * 64; i++) d.set([r, g, b, 255], 4 * i); return { data: d, w: 64, h: 64 }; };
    console.log(JSON.stringify({ right: V.defenderOf(m, 'right'), z: V.defendLogit([{"p": [81.98614917147073, 28.856666438101897], "team": 0}, {"p": [83.22299915296331, 34.79353032549313], "team": 0}, {"p": [86.81271803656679, 31.350581261017698], "team": 1}, {"p": [106.9539093356302, 0.7927637972791075], "team": 0}, {"p": [88.52826077010621, 37.22075607394284], "team": 0}, {"p": [89.4208468740287, 37.085503291778636], "team": 1}, {"p": [94.04225273792918, 32.916545500065894], "team": 0}, {"p": [94.62283942944782, 33.196230580300266], "team": 1}, {"p": [99.42268614833255, 32.073953032414934], "team": 1}, {"p": [102.863715143571, 30.5094852945583], "team": 1}, {"p": [104.36648487525488, 29.851549875943626], "team": 1}, {"p": [102.02198997638372, 32.51413209701506], "team": 1}, {"p": [101.2377021079503, 33.69290537212913], "team": 0}, {"p": [102.53804602590013, 32.27885104557569], "team": 0}, {"p": [101.82941432737287, 33.53200406448029], "team": 1}, {"p": [102.10479162432962, 33.572493159536975], "team": 0}, {"p": [102.43658950121875, 33.71939857672271], "team": 1}], [103.30502672593599, 33.34307741144645]), left: V.defenderOf(m, 'left'), attacker: V.direction(m, 'right', 0, 'auto').away, defender: V.direction(m, 'right', 1, 'auto').away, forced: V.direction(m, 'right', 1, 'seen').away,
      none: V.direction(V.newMatch(), 'right', 1, 'auto').known, carrier: away.carrier, mates: away.teammates.length, keeper: away.keeper, grass: V.notPlay(img(60, 130, 50)), crowd: V.notPlay(img(120, 110, 120)), big: V.closeUp([{ box: [0, 0, 100, 400] }], 720) }));
    """
    r = json.loads(subprocess.run(["node", "-e", js, STATIC], capture_output=True, text=True, check=True).stdout)
    assert (r["right"], r["left"], r["attacker"], r["defender"], r["forced"], r["none"]) == (1, 0, False, True, False, False)
    assert abs(r["z"] - (-2.633876447520181)) < 0.01      # same number as the python fit
    assert r["carrier"] == [20, 60] and r["mates"] == 2 and r["keeper"] is None
    assert (r["grass"], r["crowd"], r["big"]) == (False, True, True)
