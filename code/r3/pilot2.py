"""R3 pilot 2 (dev data only): one-shot vs ladders; tip and total (base fee at inclusion + tip) cost.
In-sample oracle calibration of one offset to a 10% deadline-miss rate. Not a result."""
import numpy as np, sys, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "data" / "r3_eth_slim.npz")
b = d["block"]; lo, hi, K = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); fmode = sys.argv[4]
alpha = 0.1; EPS = 1e-3
m = (b >= lo - 50) & (b < hi + K + 1)
R25 = d["R"][m, 1].astype(np.float64); BF = d["base_fee"][m].astype(np.float64)
off = 50; n = len(R25) - K - 1 - off
if fmode == "cur": F = R25
else: F = np.exp(pd.Series(np.log(R25 + EPS)).rolling(int(fmode[3:]), min_periods=1).median().values) - EPS
idx = off + np.arange(n)
fut = np.stack([R25[idx + 1 + j] for j in range(K)], 1)
Fj = np.stack([F[idx + j] for j in range(K)], 1)
bfut = np.stack([BF[idx + 1 + j] for j in range(K)], 1)
def run(bids):
    inc = bids >= fut; anyi = inc.any(1); first = np.where(anyi, inc.argmax(1), 0)
    ii = np.arange(n); tip = np.where(anyi, bids[ii, first], np.nan); tot = tip + np.where(anyi, bfut[ii, first], np.nan)
    return 1 - anyi.mean(), tip, tot, np.where(anyi, first, -1)
def calib(make):
    a, z = -10.0, 10.0
    for _ in range(45):
        q = (a + z) / 2
        if run(make(q))[0] > alpha: a = q
        else: z = q
    return z
res = {}
def rep(name, make):
    q = calib(make); mr, tip, tot, first = run(make(q))
    res[name] = (np.nanmean(tip), np.nanmean(tot))
    print(f"{name:30s} q={q:+.2f} miss={mr:.4f} tip_mean={np.nanmean(tip):.4f} tip_med={np.nanmedian(tip):.4f} "
          f"total_mean={np.nanmean(tot):.4f} delay={np.mean(first[first>=0]):.2f}", flush=True)
E = lambda x: np.exp(x)
print(f"== {lo}-{hi} K={K} F={fmode} n={n} medR25={np.median(R25):.4f} medBF={np.median(BF):.2f}")
rep("one-shot", lambda q: np.repeat(((F[idx] + EPS) * E(q) - EPS)[:, None], K, 1))
for r in [1.5, 2.0, 3.0]:
    rep(f"fixed-ratio r={r}", lambda q, r=r: ((F[idx] + EPS) * E(q))[:, None] * r ** np.arange(K)[None] - EPS)
rep("re-quote fresh", lambda q: (Fj + EPS) * E(q) - EPS)
for a in [-1.0, -0.5, 0.0]:
    for s in [0.0, 0.7]:
        def mk(q, a=a, s=s):
            B = (Fj + EPS) * E(a + s * np.arange(K))[None] - EPS
            B[:, -1] = np.maximum((Fj[:, -1] + EPS) * E(q) - EPS, B[:, -1]); return B
        rep(f"fresh ladder a={a} s={s} +final", mk)
