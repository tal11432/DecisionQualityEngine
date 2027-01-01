"""Annotations only (no images) of SoccerNet Game State sequences, to measure which rule finds the team defending the goal in view. Local testing only.
Usage: python app/stage0/fetch_labels.py <split> <n>"""
import json, os, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_testset import Remote, ROOT
URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/{}.zip"

def main(split, n):
    d = os.path.join(ROOT, "data", "dirset", split); os.makedirs(d, exist_ok=True); z = zipfile.ZipFile(Remote(URL.format(split)))
    names = sorted(x for x in z.namelist() if x.endswith("/Labels-GameState.json")); step = max(1, len(names) // n)
    for name in names[::step][:n]:
        lab = json.loads(z.read(name)); images = sorted(lab["images"], key=lambda i: i["file_name"])[::25]; by = {}
        for a in lab["annotations"]: by.setdefault(a["image_id"], []).append(a)
        out = [[[a["attributes"]["role"], a["attributes"].get("team"), a["bbox_pitch"]["x_bottom_middle"], a["bbox_pitch"]["y_bottom_middle"]] for a in by.get(i["image_id"], []) if a.get("bbox_pitch") and a.get("attributes", {}).get("role")] for i in images]
        json.dump(out, open(os.path.join(d, name.split("/")[-2] + ".json"), "w"))
    print(split, len(os.listdir(d)), "sequences")

if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]))
