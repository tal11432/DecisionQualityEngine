import json, os, shutil, subprocess
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _node_env():
    if not shutil.which("node") or not shutil.which("npm"):
        return None
    env = dict(os.environ, NODE_PATH=subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip())
    ok = subprocess.run(["node", "-e", "require('playwright').chromium.launch().then(b => b.close())"], env=env, capture_output=True).returncode == 0
    return env if ok else None


def test_pages_load_and_score():
    env = _node_env()
    if env is None:
        pytest.skip("node with playwright and a browser is not available")
    r = json.loads(subprocess.run(["node", os.path.join(HERE, "e2e_pages.js")], env=env, capture_output=True, text=True, check=True, timeout=120).stdout)
    assert r["errs"] == [] and r["rows"] >= 1


def test_failures_are_explained_in_hebrew():
    env = _node_env()
    if env is None:
        pytest.skip("node with playwright and a browser is not available")
    r = json.loads(subprocess.run(["node", os.path.join(HERE, "e2e_errors.js")], env=env, capture_output=True, text=True, check=True, timeout=120).stdout)
    assert r["errs"] == [] and r["video"] and r["live"] and "(failed to load" in r["why"]
