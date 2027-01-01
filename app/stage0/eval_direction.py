"""Which team defends the goal the camera is looking at? Rules tried on annotations: data/dirset/<split>/*.json (one frame per second).
A frame counts when most people are in one half (the camera shows that goal). Truth: team "left" defends the goal at x = -52.5."""
import glob, json, sys
from statistics import mean, median

def rules(a, b):   # a, b: distances from the goal line of the two teams' outfield players
    return {"nearest player": min(a) < min(b), "mean of 3 nearest": mean(sorted(a)[:3]) < mean(sorted(b)[:3]),
            "mean distance": mean(a) < mean(b), "median distance": median(a) < median(b)}

def main(split):
    total, right, seqs = 0, {}, {}
    for f in sorted(glob.glob(f"data/dirset/{split}/*.json")):
        per = {}
        for frame in json.load(open(f)):
            ppl = [p for p in frame if p[0] in ("player", "goalkeeper")]
            if len(ppl) < 8: continue
            mx = median(p[2] for p in ppl)
            if abs(mx) < 20: continue
            side = "right" if mx > 0 else "left"; gx = 52.5 if mx > 0 else -52.5
            d = {t: [abs(gx - p[2]) for p in ppl if p[0] == "player" and p[1] == t] for t in ("left", "right")}
            if min(len(v) for v in d.values()) < 3: continue
            total += 1
            for k, v in rules(d["left"], d["right"]).items():
                ok = ("left" if v else "right") == side; right[k] = right.get(k, 0) + ok; per.setdefault(k, []).append(ok)
        for k, v in per.items(): seqs.setdefault(k, []).append(sum(v) > len(v) / 2)
    print(f"{split}: {total} frames with one goal in view")
    for k in right: print(f"  {k:20s} frames {100 * right[k] / total:.0f}%   sequences by majority vote {sum(seqs[k])}/{len(seqs[k])}")

if __name__ == "__main__": main(sys.argv[1])
