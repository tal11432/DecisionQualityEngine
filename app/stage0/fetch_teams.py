"""Frames with annotated people from many SoccerNet Game State sequences, to measure team classification. data/teamset/<split>/ (git-ignored, local testing only; delete after use).
Usage: python app/stage0/fetch_teams.py <split> <sequences> <frames_per_sequence>"""
import json, os, sys, time, urllib.error, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_testset import Remote, ROOT
URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/{}.zip"

def retry(f):
    for wait in (30, 60, 120, 240, None):
        try: return f()
        except urllib.error.HTTPError as e:
            if e.code != 429 or wait is None: raise
            print("rate limited, waiting", wait, flush=True); time.sleep(wait)

def main(split, n, k):
    z = retry(lambda: zipfile.ZipFile(Remote(URL.format(split))))
    seqs = sorted(x.rsplit("/", 1)[0] for x in z.namelist() if x.endswith("Labels-GameState.json")); step = max(1, len(seqs) // n)
    for seq in seqs[step // 2::step][:n]:
        d = os.path.join(ROOT, "data", "teamset", split, os.path.basename(seq))
        if os.path.exists(os.path.join(d, "labels.json")): continue
        os.makedirs(d, exist_ok=True); lab = retry(lambda: json.loads(z.read(seq + "/Labels-GameState.json")))
        images = sorted(lab["images"], key=lambda i: i["file_name"]); picked = images[len(images) // (2 * k)::len(images) // k][:k]; by = {}
        for a in lab["annotations"]: by.setdefault(a["image_id"], []).append(a)
        out = []
        for j, im in enumerate(picked):
            open(os.path.join(d, f"{j}.jpg"), "wb").write(retry(lambda: z.read(f"{seq}/img1/{im['file_name']}")))
            out.append([{"role": a["attributes"]["role"], "team": a["attributes"].get("team"), "box": [a["bbox_image"][c] for c in ("x", "y", "w", "h")]}
                        for a in by.get(im["image_id"], []) if a.get("bbox_image") and a.get("attributes", {}).get("role") and a["attributes"]["role"] != "ball"])
        json.dump(out, open(os.path.join(d, "labels.json"), "w")); print(os.path.basename(seq), flush=True)

if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
