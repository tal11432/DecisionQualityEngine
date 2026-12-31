"""Amendment Q: noise floor of the gap (best option vs option taken), method of DQ-v12b. Usage: python eval_v19_floor.py   (DQ_PASS_VALUE=chain for the control)."""
import os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
from dscore import score as S, core
from dscore.core import Situation
Dd = pd.read_pickle(f"{D}/v19_dec.pkl"); Dd = Dd[Dd.ax >= 80].reset_index(drop=True)
EDGES = [0, .005, .01, .02, .03, .05, .08, .12, .20, 9]; K = np.array([120 / 105, 80 / 68]); SCALE = dict(shot=0.10, pass_=0.09, carry=0.178, turnover=0.0)
def value(s, spec):
    k, t = spec
    if k == "shot": return core.shot_value(s)[2]
    if k == "pass": return S.pass_value(s, t)["v"]
    if k == "carry": return S.carry_value(s, t)["v"]
    return -S.loss_danger(s.a, s.O, np.array(s.mates, float).reshape(-1, 2), "pass")
def base(i):
    r = Dd.iloc[i]; s = Situation([r.ax, r.ay], r.opps.astype(float), list(r.mates.astype(float)), r.gk)
    j = S.judge(s, ("shot",) if r.kind == "shot" else (r.kind, [r.tx, r.ty]))
    if j["gap_xg"] <= 1e-9: return None
    b = j["best"]; best = (b["kind"], None if b["target"] is None else np.array(b["target"], float))
    mate = None                                                # the teammate the best pass goes to, so that he moves with his target
    if best[0] == "pass": mate = int(np.argmin([np.hypot(*(m - best[1])) for m in s.mates]))
    longp = (best[0] == "pass" and b.get("d", 0) > 15) or (r.kind == "pass" and j["chosen"].get("d", 0) > 15)
    return dict(i=i, c=j["gap_xg"], best=best, mate=mate, long=longp, best_kind=best[0], taken=r.kind)
def stab(args):
    b, sig = args; r = Dd.iloc[b["i"]]; g = np.random.default_rng(b["i"]); same = 0; n = 100
    a0 = np.array([r.ax, r.ay], float); O0 = r.opps.astype(float); T0 = r.mates.astype(float); gk0 = np.array([118.0, 40.0]) if r.gk is None else np.array(r.gk, float)
    for _ in range(n):
        J = lambda shape: g.normal(0, sig, shape) * K
        T = T0 + J(T0.shape); s = Situation(a0 + J(2), O0 + J(O0.shape), list(T), gk0 + J(2))
        bt = b["best"][1]
        if b["best"][0] == "pass": bt = T[b["mate"]]
        taken = ("shot", None) if r.kind == "shot" else (r.kind, np.array([r.tx, r.ty], float) + J(2))
        sc = lambda k: float(np.exp(g.normal(0, SCALE[k + "_" if k == "pass" else k])))
        same += value(s, (b["best"][0], bt)) * sc(b["best"][0]) > value(s, taken) * sc(taken[0])
    return same / n
if __name__ == "__main__":
    print("pass value:", "chain (control)" if os.environ.get("DQ_PASS_VALUE") == "chain" else "amendment O", f"| Euro 2024 attacking-third decisions {len(Dd)}")
    with Pool(4) as pool:
        B = [b for b in pool.map(base, range(len(Dd)), chunksize=50) if b]
        print(f"best differs from taken: {len(B)}; share of all decisions with gap >= 0.03: {sum(b['c'] >= .03 for b in B) / len(Dd) * 100:.1f}%")
        rng = np.random.default_rng(0)
        for lab, sig, sel in (("short (no pass over 15 m), sigma 0.80 m", 0.80, lambda b: not b["long"]), ("long (a pass over 15 m involved), sigma 1.98 m", 1.98, lambda b: b["long"])):
            rows = []
            for lo, hi in zip(EDGES[:-1], EDGES[1:]):
                g = [b for b in B if sel(b) and lo <= b["c"] < hi]; pick = [g[k] for k in rng.permutation(len(g))[:200]]
                st = pool.map(stab, [(b, sig) for b in pick], chunksize=4) if pick else []
                rows.append((lo, hi, len(g), len(pick), np.mean(st) if st else np.nan))
            floor = next((lo for i, (lo, hi, n, m, v) in enumerate(rows) if m and v >= .90 and all(r[4] >= .90 for r in rows[i:] if r[3])), None)
            print(f"\n== {lab}")
            for lo, hi, n, m, v in rows: print(f"   gap [{lo}, {'inf' if hi == 9 else hi}): pool {n}, sampled {m}, stability {v:.3f}")
            sub = [b["c"] for b in B if sel(b)]
            print(f"   FLOOR* = {floor if floor is not None else 'not reached'}" + (f"; decisions of this class above it: {np.mean(np.array(sub) >= floor) * len(sub) / len(Dd) * 100:.1f}% of all decisions" if floor is not None else ""))
