"""R3 pilot (dev data only): structural cost of one-shot vs escalation at equal deadline-miss rate.
In-sample oracle calibration of a single offset (upper bound on what calibration can do); not a result."""
import numpy as np, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "data" / "r3_eth_slim.npz")
b = d["block"]; R = d["R"].astype(np.float64)
lo, hi = int(sys.argv[1]), int(sys.argv[2]); K = int(sys.argv[3]); alpha = 0.1
m = (b >= lo) & (b < hi + K + 1)
R25 = R[m, 1]; n = len(R25) - K - 1
EPS = 1e-3
F = R25  # base predictor: current block p25
fut = np.stack([R25[1 + j: 1 + j + n] for j in range(K)], 1)      # R_{t+1..t+K}
Fj = np.stack([F[j: j + n] for j in range(K)], 1)                  # info at t+j-1
def run(bids):  # bids n x K (bid for block t+j); returns miss rate, mean paid among included, mean paid incl. misses at final bid
    inc = bids >= fut
    first = np.where(inc.any(1), inc.argmax(1), -1)
    miss = first < 0
    paid = np.where(miss, np.nan, bids[np.arange(n), np.maximum(first, 0)])
    return miss.mean(), np.nanmean(paid), first
def calib(make, lo_q=-8, hi_q=8):
    for _ in range(50):
        q = (lo_q + hi_q) / 2
        mr, _, _ = run(make(q))
        if mr > alpha: lo_q = q
        else: hi_q = q
    return hi_q
def report(name, make):
    q = calib(make); mr, cost, first = run(make(q))
    print(f"{name:34s} q={q:+.3f} miss={mr:.4f} paid={cost:.5f} incl@1={np.mean(first==0):.3f}", flush=True)
    return cost
g = lambda x: np.exp(x)
print("blocks", lo, hi, "K", K, "n", n, "median R25", np.median(R25))
c1 = report("one-shot F_t e^q", lambda q: np.repeat((F[:n] + EPS)[:, None] * g(q) - EPS, K, 1))
for r in [1.1, 1.25, 1.5, 2.0]:
    report(f"fixed-ratio escal r={r}", lambda q, r=r: ((F[:n] + EPS) * g(q))[:, None] * r ** np.arange(K)[None] - EPS)
report("re-quote fresh F e^q", lambda q: (Fj + EPS) * g(q) - EPS)
for a in [-1.0, -0.5, 0.0, 0.5]:
    def mk(q, a=a):
        B = (Fj + EPS) * g(a) - EPS
        B[:, -1] = np.maximum((Fj[:, -1] + EPS) * g(q) - EPS, B[:, -1]); return B
    report(f"probe a={a} then final q", mk)
