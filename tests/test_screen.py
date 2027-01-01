import shutil, subprocess, pathlib
import pytest

@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_screen_straightening():
    r = subprocess.run(["node", str(pathlib.Path(__file__).parent / "test_screen.js")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
