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
