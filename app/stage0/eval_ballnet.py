"""Ball detector on whole pictures it was not trained on (data/ballset/<split>). A hit is a peak within 10 px (of 1280) of the annotated ball.
Usage: python app/stage0/eval_ballnet.py <split>"""
import os, sys
import numpy as np
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_ball import ROOT, frames, load

def main(split):
    sess = ort.InferenceSession(os.path.join(ROOT, "app", "static", "ball_net.onnx"), providers=["CPUExecutionProvider"])
    for still in (False, True):
        res, absent = [], []
        for seq, j, lab in frames(split):
            img = load(seq, j).astype(np.float32) / 255 - 0.5
            if still:
                img = np.concatenate([img[:, :, 3:6]] * 3, axis=2)
            z = sess.run(None, {"x": img.transpose(2, 0, 1)[None]})[0][0, 0]
            iy, ix = np.unravel_index(np.argmax(z), z.shape); p = 1 / (1 + np.exp(-z[iy, ix]))
            if lab[1]:
                top = np.argsort(z.ravel())[::-1]; cands = []
                for f in top[:400]:
                    y, x = divmod(int(f), z.shape[1])
                    if all(abs(x - a) + abs(y - b) > 8 for a, b in cands):
                        cands.append((x, y))
                    if len(cands) == 5:
                        break
                hit = lambda c: np.hypot(2 * c[0] + 0.5 - lab[1][0], 2 * c[1] + 0.5 - lab[1][1]) <= 10
                res.append((p, hit((ix, iy)), any(hit(c) for c in cands)))
            else:
                absent.append(p)
        n = len(res)
        print(f"{split} {'one still picture' if still else 'three frames'}: ball visible in {n} pictures; strongest peak is the ball {100 * sum(r[1] for r in res) / n:.0f}%, among 5 strongest {100 * sum(r[2] for r in res) / n:.0f}%")
        for th in (0.2, 0.4, 0.6):
            sel = [r for r in res if r[0] >= th]
            false = sum(a >= th for a in absent)
            print(f"   confidence >= {th}: answers on {100 * len(sel) / n:.0f}% of pictures, right on {100 * sum(r[1] for r in sel) / max(1, len(sel)):.0f}% of those; answers on {false} of {len(absent)} pictures without a ball")

if __name__ == "__main__":
    main(sys.argv[1])
