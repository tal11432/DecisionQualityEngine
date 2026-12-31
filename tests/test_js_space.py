"""The experimental pass-into-space search (amendment S): sanity of the JavaScript function."""
import json, os, shutil, subprocess
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS = """
globalThis.window={};require(ROOT+'/app/static/models.js');const DS=require(ROOT+'/app/static/engine.js');
const s={carrier:[96,14],teammates:[[105,44],[108,18]],opponents:[[108,50],[110,18]],keeper:[117,38]};
const top=DS.spaceSearch(s,3),near=DS.spacePoint(s,[110,40]),blocked=DS.spacePoint(Object.assign({},s,{opponents:s.opponents.concat([[110,40]])}),[110,40]);
const off=DS.spaceSearch({carrier:[96,14],teammates:[[119,40]],opponents:[[100,40],[101,30],[102,50],[95,5],[95,12],[95,19],[95,26],[95,33],[95,47],[95,54]],keeper:[119,38]},3);
console.log(JSON.stringify({top,near,blocked,off}));
"""

@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_space_search_is_sane():
    r = json.loads(subprocess.run(["node", "-e", JS.replace("ROOT", json.dumps(ROOT), 2)], capture_output=True, text=True, check=True).stdout)
    assert len(r["top"]) == 3 and [t["q"] for t in r["top"]] == sorted((t["q"] for t in r["top"]), reverse=True)
    assert all(0 <= t["p"] <= 1 and 0 <= t["score"] <= 100 for t in r["top"])
    assert r["blocked"]["p"] < r["near"]["p"] * 0.5              # an opponent standing on the target takes it away
    assert r["off"] == []                                       # the only teammate is certainly offside
