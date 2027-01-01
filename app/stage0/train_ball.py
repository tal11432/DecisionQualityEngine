"""Train the small ball detector on data/ballset (fetch_ball.py) with JAX on the CPU.

Input: three frames (t-2, t, t+2) of a 1280x720 picture, 9 channels, values 0..1 minus 0.5. Output: a heat map at half resolution (logits); the ball is its peak.
A single picture is fed three times, which training imitates part of the time.

Usage: python app/stage0/train_ball.py prepare
       python app/stage0/train_ball.py train <minutes> [--resume]
"""
import glob, json, os, pickle, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data", "ballset")
BIG, CROP = 320, 192
CH = {"d1": (9, 16), "d1b": (16, 16), "d2": (16, 32), "d2b": (32, 32), "d3": (32, 64), "d3b": (64, 64), "u2": (96, 32), "u1": (48, 16), "out": (16, 1)}
STRIDE = {"d1": 2, "d2": 2, "d3": 2}


def frames(split):
    for seq in sorted(glob.glob(os.path.join(DATA, split, "*"))):
        f = os.path.join(seq, "labels.json")
        if os.path.exists(f):
            for j, lab in enumerate(json.load(open(f))):
                yield seq, j, lab


def load(seq, j):
    return np.concatenate([np.asarray(Image.open(os.path.join(seq, f"{j:02d}_{k}.jpg"))) for k in range(3)], axis=2)     # H x W x 9


def prepare(split="train"):
    """Fixed 320x320 windows so that training never decodes jpg: one around the ball (anywhere inside it) and two elsewhere per triplet."""
    rng = np.random.default_rng(0)
    items = list(frames(split))
    X = np.lib.format.open_memmap(os.path.join(DATA, f"{split}_x.npy"), "w+", np.uint8, (3 * len(items), BIG, BIG, 9))
    P = np.full((3 * len(items), 3, 2), -1e4, np.float32)            # ball position in each window, for each of the three frames
    n = 0
    for seq, j, lab in items:
        img = load(seq, j)
        h, w = img.shape[:2]
        for which in range(3):
            if which == 0 and lab[1]:
                x0 = int(np.clip(lab[1][0] - rng.uniform(40, BIG - 40), 0, w - BIG))
                y0 = int(np.clip(lab[1][1] - rng.uniform(40, BIG - 40), 0, h - BIG))
            else:
                x0, y0 = int(rng.integers(0, w - BIG)), int(rng.integers(h // 6, h - BIG))
            X[n] = img[y0:y0 + BIG, x0:x0 + BIG]
            for k in range(3):
                if lab[k]:
                    P[n, k] = (lab[k][0] - x0, lab[k][1] - y0)
            n += 1
    np.save(os.path.join(DATA, f"{split}_p.npy"), P)
    X.flush()
    print(split, len(items), "triplets,", n, "windows")


# ---------------------------------------------------------------- model
def init(seed=0):
    rng = np.random.default_rng(seed)
    P = {k: {"w": (rng.standard_normal((o, i, 3, 3)) * np.sqrt(2 / (i * 9))).astype(np.float32), "b": np.zeros(o, np.float32)} for k, (i, o) in CH.items()}
    P["out"]["w"] *= 0.1
    P["out"]["b"] += -4.6                                            # start by saying "no ball" almost everywhere
    return P


def forward(P, x):
    """x: N x 9 x H x W (H, W multiples of 8). Returns N x H/2 x W/2 logits."""
    import jax
    import jax.numpy as jnp

    def conv(name, v, act=True):
        s = STRIDE.get(name, 1)
        v = jax.lax.conv_general_dilated(v, P[name]["w"], (s, s), [(1, 1), (1, 1)], dimension_numbers=("NCHW", "OIHW", "NCHW"))
        v = v + P[name]["b"][None, :, None, None]
        return jax.nn.relu(v) if act else v

    up = lambda v: jnp.repeat(jnp.repeat(v, 2, axis=2), 2, axis=3)
    a = conv("d1b", conv("d1", x))
    b = conv("d2b", conv("d2", a))
    c = conv("d3b", conv("d3", b))
    v = conv("u2", jnp.concatenate([up(c), b], axis=1))
    v = conv("u1", jnp.concatenate([up(v), a], axis=1))
    return conv("out", v, False)[:, 0]


# ---------------------------------------------------------------- training
def batch(X, P, rng, n):
    xs = np.empty((n, CROP, CROP, 9), np.float32)
    ys = np.zeros((n, CROP // 2, CROP // 2), np.float32)
    has = np.flatnonzero(P[:, 1, 0] > -1e3)
    gy, gx = np.mgrid[0:CROP // 2, 0:CROP // 2]
    for i in range(n):
        idx = rng.choice(has) if rng.random() < 0.65 else rng.integers(len(P))
        scale = float(np.exp(rng.uniform(np.log(0.75), np.log(1.35))))      # zoom: the ball from about 4 to 10 pixels
        size = int(round(CROP / scale))
        p = P[idx, 1]
        if p[0] > -1e3 and rng.random() < 0.85:
            x0 = int(np.clip(p[0] - rng.uniform(8, size - 8), 0, BIG - size))
            y0 = int(np.clip(p[1] - rng.uniform(8, size - 8), 0, BIG - size))
        else:
            x0, y0 = int(rng.integers(0, BIG - size + 1)), int(rng.integers(0, BIG - size + 1))
        w = X[idx, y0:y0 + size, x0:x0 + size]
        ii = (np.arange(CROP) * size // CROP)
        v = w[ii][:, ii].astype(np.float32) / 255.0
        if rng.random() < 0.25:                                             # a still picture: the same frame three times
            v = np.concatenate([v[:, :, 3:6]] * 3, axis=2)
        v = (v - v.mean()) * rng.uniform(0.75, 1.25) + v.mean() + rng.uniform(-0.12, 0.12)
        v = v * np.tile(rng.uniform(0.9, 1.1, 3), 3).astype(np.float32)
        flip = rng.random() < 0.5
        if flip:
            v = v[:, ::-1]
        xs[i] = v - 0.5
        if p[0] > -1e3:
            cx, cy = (p[0] - x0) * CROP / size, (p[1] - y0) * CROP / size
            if flip:
                cx = CROP - 1 - cx
            if 0 <= cx < CROP and 0 <= cy < CROP:
                hx, hy = cx / 2 - 0.25, cy / 2 - 0.25
                g = np.exp(-((gx - hx) ** 2 + (gy - hy) ** 2) / (2 * 1.3 ** 2))
                g[int(np.clip(round(hy), 0, CROP // 2 - 1)), int(np.clip(round(hx), 0, CROP // 2 - 1))] = 1.0
                ys[i] = g
    return xs.transpose(0, 3, 1, 2), ys


def train(minutes, resume=False):
    import jax
    import jax.numpy as jnp
    import optax

    X = np.load(os.path.join(DATA, "train_x.npy"), mmap_mode="r")
    X = np.asarray(X)                                                       # keep it in memory
    Pts = np.load(os.path.join(DATA, "train_p.npy"))
    path = os.path.join(DATA, "ball_net.pkl")
    params = pickle.load(open(path, "rb")) if resume and os.path.exists(path) else init()

    def loss(p, x, y):                                                      # penalty-reduced focal loss of CenterNet
        z = forward(p, x)
        pr = jnp.clip(jax.nn.sigmoid(z), 1e-5, 1 - 1e-5)
        pos = (y >= 0.999).astype(jnp.float32)
        lp = -jnp.log(pr) * (1 - pr) ** 2 * pos
        ln = -jnp.log(1 - pr) * pr ** 2 * (1 - y) ** 4 * (1 - pos)
        return (lp.sum() + ln.sum()) / jnp.maximum(pos.sum(), 1.0)

    total = int(minutes * 60 * 5.5)
    sched = optax.warmup_cosine_decay_schedule(1e-5, 2e-3, 300, max(total, 400), 1e-5)
    opt = optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(sched, weight_decay=0.02))
    state = opt.init(params)

    @jax.jit
    def step(p, s, x, y):
        l, g = jax.value_and_grad(loss)(p, x, y)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s, l

    rng = np.random.default_rng(1)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(1)
    nxt = pool.submit(batch, X, Pts, rng, 16)
    start, i, running = time.time(), 0, None
    while time.time() - start < minutes * 60:
        x, y = nxt.result()
        nxt = pool.submit(batch, X, Pts, rng, 16)
        params, state, l = step(params, state, x, y)
        running = float(l) if running is None else 0.98 * running + 0.02 * float(l)
        i += 1
        if i % 500 == 0:
            pickle.dump(jax.tree_util.tree_map(np.asarray, params), open(path, "wb"))
            print(f"step {i} loss {running:.3f} {(time.time() - start) / 60:.1f} min", flush=True)
    pickle.dump(jax.tree_util.tree_map(np.asarray, params), open(path, "wb"))
    print("done", i, "steps, loss", running)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        train(float(sys.argv[2]), "--resume" in sys.argv)
