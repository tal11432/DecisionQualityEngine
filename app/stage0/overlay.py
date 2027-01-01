"""Draw the fitted pitch (and optionally the detected line pixels) on test frames: python overlay.py <dir> <results.json> <out.png> [keys...]"""
import json, sys, numpy as np
from PIL import Image, ImageDraw
d, res, out = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]; by = {r["key"]: r for r in res}
keys = sys.argv[4:] or [r["key"] for r in sorted(res, key=lambda r: -(r.get("median") or 99))][:12]
segs = [((105,0),(105,68)),((99.5,24.84),(99.5,43.16)),((99.5,24.84),(105,24.84)),((99.5,43.16),(105,43.16)),((88.5,13.84),(88.5,54.16)),((88.5,13.84),(105,13.84)),((88.5,54.16),(105,54.16)),((52.5,0),(105,0)),((52.5,68),(105,68)),((52.5,0),(52.5,68))]
tiles = []
for k in keys:
    r = by[k]; im = Image.open(f"{d}/{k}.jpg").convert("RGB"); g = ImageDraw.Draw(im)
    if r.get("H"):
        H = np.array(r["H"]).reshape(3, 3)
        for i, (a, b) in enumerate(segs):
            pts = []
            for t in np.linspace(0, 1, 80):
                v = H @ [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 1]
                if v[2] > 0.05: pts.append((v[0] / v[2], v[1] / v[2]))
            if len(pts) > 1: g.line(pts, fill=(255, 0, 0) if i == 0 else (0, 255, 255) if i < 4 else (255, 0, 255), width=2)
    g.rectangle([0, 0, 420, 22], fill=(0, 0, 0)); g.text((6, 5), f"{k} med={r.get('median') or -1:.2f} conf={r['confident']} frac={r.get('fraction') or 0:.2f} expl={r.get('explained') or 0:.2f}", fill=(255, 255, 0))
    tiles.append(im.resize((640, 360)))
M = Image.new("RGB", (1280, 360 * ((len(tiles) + 1) // 2)))
for i, t in enumerate(tiles): M.paste(t, ((i % 2) * 640, (i // 2) * 360))
M.save(out)
