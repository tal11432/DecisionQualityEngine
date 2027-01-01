"""Stage 0 test set for players/ball: broadcast frames with boxes, roles and teams from SoccerNet Game State Reconstruction (HTTP range reads of single members).
Local testing only: written to data/playerset/ (git-ignored), never committed or published. Frames are kept only when a penalty-area line is annotated (the tool needs the goal end).
Usage: python app/stage0/fetch_players.py [frames_per_split]"""
import io, json, os, random, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_testset import Remote, ROOT
OUT = os.path.join(ROOT, "data", "playerset"); URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/{}.zip"

def main(n):
    for split in ("valid", "test"):
        d = os.path.join(OUT, split); os.makedirs(d, exist_ok=True); f = Remote(URL.format(split)); z = zipfile.ZipFile(f)
        seqs = sorted({x.rsplit("/", 1)[0] for x in z.namelist() if x.endswith("Labels-GameState.json")}); random.Random(0).shuffle(seqs); got = 0
        for seq in seqs:                                        # at most two frames per 30 s sequence
            lab = json.loads(z.read(seq + "/Labels-GameState.json")); images = {i["image_id"]: i for i in lab["images"]}; by = {}
            for a in lab["annotations"]: by.setdefault(a["image_id"], []).append(a)
            ids = sorted(images); random.Random(seq).shuffle(ids); used = 0
            for i in ids:
                anns = by.get(i, []); lines = next((a.get("lines") for a in anns if a.get("lines")), None)
                if not lines or not any(k.startswith("Big rect.") and "main" in k for k in lines): continue
                if not any(a.get("attributes", {}).get("role") == "ball" for a in anns): continue
                key = f"{os.path.basename(seq)}_{images[i]['file_name'][:-4]}"
                open(os.path.join(d, key + ".jpg"), "wb").write(z.read(f"{seq}/img1/{images[i]['file_name']}"))
                json.dump([{"role": a["attributes"]["role"], "team": a["attributes"].get("team"), "box": [a["bbox_image"][k] for k in ("x", "y", "w", "h")]} for a in anns if a.get("bbox_image") and a.get("attributes", {}).get("role")], open(os.path.join(d, key + ".json"), "w"))
                got += 1; used += 1
                if used >= 2 or got >= n: break
            if got >= n: break
        print(f"{split}: {got} frames from {len(seqs)} sequences, {f.bytes / 1e6:.0f} MB read of {f.size / 1e6:.0f}", flush=True)

if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
