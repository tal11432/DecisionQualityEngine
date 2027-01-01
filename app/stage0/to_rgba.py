"""Decode the test frames to raw RGBA (width, height header) so node can read them without image libraries."""
import glob, struct, sys
from PIL import Image
for f in glob.glob(sys.argv[1] + "/*.jpg"):
    im = Image.open(f).convert("RGBA"); open(f[:-4] + ".rgba", "wb").write(struct.pack("<II", *im.size) + im.tobytes())
