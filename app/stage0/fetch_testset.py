"""Stage 0 test set: broadcast frames with hand-annotated pitch lines from the SoccerNet calibration archives on Hugging Face.
Only the needed members are read with HTTP range requests. The images are for local testing only (no licence is stated on the dataset page): they go to data/pitchset/ (git-ignored) and must not be committed or published.
Usage: python app/stage0/fetch_testset.py [n_per_split]"""
import io, json, os, sys, urllib.request, zipfile, random
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = os.path.join(ROOT, "data", "pitchset")
URL = "https://huggingface.co/datasets/SoccerNet/SN-Calibration-2023/resolve/main/{}.zip"

class Remote(io.RawIOBase):
    """A seekable read-only view of a remote file (range requests with a read-ahead buffer)."""
    def __init__(self, url):
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60)
        self.url = r.geturl(); self.size = int(r.headers["Content-Range"].split("/")[1]); self.pos = 0; self.buf = (0, b""); self.bytes = 0
    def seekable(self): return True
    def readable(self): return True
    def seek(self, off, whence=0): self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off); return self.pos
    def tell(self): return self.pos
    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0: return b""
        a, b = self.buf
        if not (a <= self.pos and self.pos + n <= a + len(b)):
            end = min(self.size, self.pos + max(n, 1 << 17)) - 1
            data = urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"}), timeout=120).read(); self.bytes += len(data); a, b = self.buf = (self.pos, data)
        out = b[self.pos - a:self.pos - a + n]; self.pos += len(out); return out

def has_box(ann):   # a penalty area is visible: its front line and at least one of its sides, with the goal line
    for s in ("left", "right"):
        if f"Big rect. {s} main" in ann and (f"Big rect. {s} top" in ann or f"Big rect. {s} bottom" in ann) and f"Side line {s}" in ann: return True
    return False

def main(n):
    for split in ("valid", "test"):                              # valid = development, test = held out
        d = os.path.join(OUT, split); os.makedirs(d, exist_ok=True); f = Remote(URL.format(split)); z = zipfile.ZipFile(f)
        names = sorted(x for x in z.namelist() if x.endswith(".json") and "match_info" not in x); random.Random(0).shuffle(names); got = 0
        for name in names:
            try: ann = json.loads(z.read(name))
            except Exception: continue
            if not has_box(ann): continue
            stem = name[:-5]
            try: img = z.read(stem + ".jpg")
            except KeyError: continue
            key = os.path.basename(stem); open(os.path.join(d, key + ".jpg"), "wb").write(img); json.dump(ann, open(os.path.join(d, key + ".json"), "w")); got += 1
            if got >= n: break
        print(f"{split}: {got} frames, {f.bytes / 1e6:.0f} MB read of {f.size / 1e6:.0f}", flush=True)

if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
