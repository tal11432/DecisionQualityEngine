"""Team and goalkeeper assignment of app/static/squad.js (no model needed)."""
import json, os, shutil, subprocess
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS = """
const S=require(ROOT+'/app/static/squad.js');
// kit colours in the feature space: red, white-ish, referee, keeper
const red=[15,60,20],white=[60,0,0],ref=[10,-5,-45],green=[25,-60,30];
const at=(c,x,y)=>({color:c,foot:[x,y]});                    // identity calibration: foot is already in metres
const r={players:[at(red,80,30),at(red,85,40),at(red,90,20),at(white,92,30),at(white,95,40),at(white,97,25),at(ref,80,50),at(green,104,34)]};
r.centres=S.teams(r.players.map(p=>p.color)); S.assignTeams(r,{toPitch:[1,0,0,0,1,0,0,0,1]});
console.log(JSON.stringify({roles:r.players.map(p=>p.role),labels:S.label(r,0)}));
"""

@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_teams_keeper_and_official():
    r = json.loads(subprocess.run(["node", "-e", JS.replace("ROOT", json.dumps(ROOT), 1)], capture_output=True, text=True, check=True).stdout)
    assert r["roles"] == ["player"] * 6 + ["other", "gk"]
    assert r["labels"] == ["carrier", "mate", "mate", "opp", "opp", "opp", None, "gk"]
