"""Every 5th frame of a fetched clip as raw RGBA for eval_video.js."""
import glob, os, struct, sys
from PIL import Image
for f in sorted(glob.glob(sys.argv[1] + "/*.jpg")):
    if int(os.path.basename(f)[:-4]) % 5: continue
    im = Image.open(f).convert("RGBA"); open(f[:-4] + ".rgba", "wb").write(struct.pack("<II", *im.size) + im.tobytes())
