"""Stage 3 test clips: N consecutive frames (25 fps) of a SoccerNet Game State sequence with annotated players, as data/clipset/<seq>/ (frames, labels, clip.webm). Local testing only (git-ignored).
Usage: python app/stage0/fetch_clip.py <split> <sequence> [first] [n]"""
import json, os, subprocess, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_testset import Remote, ROOT
URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/{}.zip"

def main(split, seq, first, n):
    d = os.path.join(ROOT, "data", "clipset", seq); os.makedirs(d, exist_ok=True); z = zipfile.ZipFile(Remote(URL.format(split)))
    base = next(x for x in z.namelist() if x.endswith(seq + "/Labels-GameState.json")).rsplit("/", 1)[0]
    lab = json.loads(z.read(base + "/Labels-GameState.json")); images = sorted(lab["images"], key=lambda i: i["file_name"])[first:first + n]; out = []
    by = {}
    for a in lab["annotations"]: by.setdefault(a["image_id"], []).append(a)
    for k, im in enumerate(images):
        open(os.path.join(d, f"{k:05d}.jpg"), "wb").write(z.read(f"{base}/img1/{im['file_name']}"))
        out.append([{"id": a.get("track_id"), "role": a["attributes"]["role"], "team": a["attributes"].get("team"), "box": [a["bbox_image"][c] for c in ("x", "y", "w", "h")],
                     "pitch": [a["bbox_pitch"][c] for c in ("x_bottom_middle", "y_bottom_middle")] if a.get("bbox_pitch") else None} for a in by.get(im["image_id"], []) if a.get("bbox_image") and a.get("attributes", {}).get("role")])
    json.dump(out, open(os.path.join(d, "labels.json"), "w"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "25", "-i", os.path.join(d, "%05d.jpg"), "-c:v", "libvpx-vp9", "-b:v", "4M", "-deadline", "realtime", "-cpu-used", "5", os.path.join(d, "clip.webm")], check=True)
    print(seq, len(images), "frames", os.path.getsize(os.path.join(d, "clip.webm")) // 1000, "kB")

if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0, int(sys.argv[4]) if len(sys.argv) > 4 else 150)
