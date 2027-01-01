"""Training data for the ball detector: frame triplets (t-2, t, t+2) of SoccerNet Game State sequences with the annotated ball position, saved at 1280x720.
One range request per triplet. data/ballset/<split>/ (git-ignored, never committed or published).
Usage: python app/stage0/fetch_ball.py <split> <sequences> <triplets_per_sequence>"""
import io, json, os, sys, time, urllib.error, urllib.request, zipfile, zlib, struct
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_testset import Remote, ROOT
URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/{}.zip"

def retry(f):
    for wait in (20, 45, 90, 180, 300, None):
        try: return f()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if wait is None: raise
            print("retry after", wait, "s:", str(e)[:80], flush=True); time.sleep(wait)

def member(buf, base, info):                                      # one stored file out of a downloaded span of the zip
    p = info.header_offset - base; n, m = struct.unpack("<HH", buf[p + 26:p + 30]); s = p + 30 + n + m
    data = buf[s:s + info.compress_size]; return data if info.compress_type == 0 else zlib.decompress(data, -15)

def main(split, n, k):
    remote = retry(lambda: Remote(URL.format(split))); z = retry(lambda: zipfile.ZipFile(remote)); url = remote.url
    infos = {i.filename: i for i in z.infolist()}; seqs = sorted(x.rsplit("/", 1)[0] for x in infos if x.endswith("Labels-GameState.json")); step = max(1, len(seqs) // n)
    total = 0
    for seq in seqs[::step][:n]:
        d = os.path.join(ROOT, "data", "ballset", split, os.path.basename(seq))
        if os.path.exists(os.path.join(d, "labels.json")): continue
        os.makedirs(d, exist_ok=True); lab = retry(lambda: json.loads(z.read(seq + "/Labels-GameState.json")))
        images = sorted(lab["images"], key=lambda i: i["file_name"]); ball = {a["image_id"]: a["bbox_image"] for a in lab["annotations"] if a.get("attributes", {}).get("role") == "ball" and a.get("bbox_image")}
        centres = [int(len(images) * (j + 0.5) / k) for j in range(k)]
        def one(jc):
            j, c = jc; c = min(max(c, 2), len(images) - 4); names = [f"{seq}/img1/{images[c + o]['file_name']}" for o in (-2, 0, 2)]
            def span(lo, hi): return retry(lambda: urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}"}), timeout=120).read())
            lo = min(infos[n].header_offset for n in names); hi = max(infos[n].header_offset + infos[n].compress_size + 300 for n in names)
            if hi - lo < 2_000_000: buf = span(lo, hi); got = [(buf, lo)] * 3; size = len(buf)
            else:                                               # the archive is not in frame order: one request per file
                got = [(span(infos[n].header_offset, infos[n].header_offset + infos[n].compress_size + 300), infos[n].header_offset) for n in names]; size = sum(len(g[0]) for g in got)
            out = []
            for o, name, (buf, base) in zip((-2, 0, 2), names, got):
                Image.open(io.BytesIO(member(buf, base, infos[name]))).convert("RGB").resize((1280, 720), Image.BILINEAR).save(os.path.join(d, f"{j:02d}_{(o + 2) // 2}.jpg"), quality=93)
                b = ball.get(images[c + o]["image_id"]); out.append([(b["x"] + b["w"] / 2) * 2 / 3, (b["y"] + b["h"] / 2) * 2 / 3] if b else None)
            return j, out, size
        with ThreadPoolExecutor(3) as ex: res = sorted(ex.map(one, enumerate(centres)))
        json.dump([r[1] for r in res], open(os.path.join(d, "labels.json"), "w")); total += sum(r[2] for r in res); print(os.path.basename(seq), f"{total / 1e6:.0f} MB", flush=True)

if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
