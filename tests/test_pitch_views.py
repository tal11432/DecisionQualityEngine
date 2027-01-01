import json, os, shutil, subprocess
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_area_and_centre_views_are_calibrated():
    if not shutil.which("node"):
        pytest.skip("node is not available")
    r = json.loads(subprocess.run(["node", os.path.join(HERE, "test_pitch_views.js")], capture_output=True, text=True, check=True, timeout=120).stdout)
    for name, view in r.items():
        assert view.get("confident") and view["error"] < 1.0, (name, view)
    assert r["centre"]["centre"] and r["centreSide"]["centre"] and not r["area"]["centre"]
