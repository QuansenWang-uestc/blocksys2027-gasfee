"""R3 pilot (dev only): deadline-constrained optimal stopping on the (known-next) base fee.
Cost of stopping at step j = B_{t+j}/B_{t+1}. Rules: immediate, last, dip, tuned EMA-threshold, DP (binned state, fitted on prior 300k blocks)."""
import numpy as np, sys, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "data" / "r3_eth_w.npz")
b = d["block"]; lo, hi, K = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); TR = 300_000
m = (b >= lo - TR - 600) & (b < hi + K + 2)
B = d["base_fee"][m].astype(float); GU = d["gas_used"][m].astype(float)
lB = np.log(B)            # lB[i] = log base fee of block i (known after block i-1)
ema = {h: pd.Series(lB).ewm(halflife=h).mean().shift(1).values for h in [2, 4, 8, 16, 32]}   # uses blocks < i
gu1 = np.r_[np.nan, GU[:-1]]            # gas used of block i-1 (determined lB[i])
gu2 = pd.Series(GU).rolling(4).mean().shift(1).values
st = 600 + TR; n = len(B) - K - 2 - st
idx = st + np.arange(n)                  # decision after block t=idx; step j=1..K observes lB[t+j]
W = np.stack([lB[idx + j] for j in range(1, K + 1)], 1) - lB[idx + 1][:, None]
def evalstop(stopmask):                  # stopmask n x K bool (decide at step j); forced stop at K
    sm = stopmask.copy(); sm[:, -1] = True
    j = sm.argmax(1); c = np.exp(W[np.arange(n), j])
    return (1 - c.mean()) * 100, j.mean()
print(f"== {lo}-{hi} K={K}  oracle saving {(1 - np.exp(W.min(1))).mean()*100:.2f}%")
print(f"immediate 0.00%   last {evalstop(np.zeros_like(W, bool))[0]:+.2f}%")
dip = np.stack([lB[idx + j] < lB[idx + j - 1] for j in range(1, K + 1)], 1)
print(f"dip rule {evalstop(dip)[0]:+.2f}%")
best = (-9, None)
for h in ema:
    Z = np.stack([lB[idx + j] - ema[h][idx + j] for j in range(1, K + 1)], 1)
    for tau in np.arange(-0.10, 0.051, 0.01):
        s, dl = evalstop(Z <= tau)
        if s > best[0]: best = (s, (h, round(tau, 2), dl))
print(f"tuned EMA threshold (in-sample, optimistic) {best[0]:+.2f}% {best[1]}")
# DP on binned state x = (z = lB - ema8 quantile bin, gu1 bin, gu4 bin); transitions from training window
def state(i):
    z = lB[i] - ema[8][i]
    return z, gu1[i], gu2[i]
tr = np.arange(600, st - 1)
zq = np.quantile(lB[tr] - ema[8][tr], np.linspace(0, 1, 25)[1:-1])
def sbin(i):
    z, g1, g2 = state(i)
    return np.searchsorted(zq, z) * 9 + np.clip((g1 * 3).astype(int), 0, 2) * 3 + np.clip((g2 * 3).astype(int), 0, 2)
NSB = 24 * 9
s_tr = sbin(tr); sp_tr = sbin(tr + 1); r_tr = np.exp(lB[tr + 1] - lB[tr])
cont = {}
V = np.ones(NSB)                          # V_0: must stop -> relative cost 1
stoprule = np.zeros((K + 1, NSB), bool)
for h in range(1, K):                     # h = remaining steps after this one
    num = np.bincount(s_tr, weights=r_tr * V[sp_tr], minlength=NSB); den = np.bincount(s_tr, minlength=NSB)
    C = np.where(den > 50, num / np.maximum(den, 1), 1.0)   # expected relative continuation cost
    stoprule[h] = C >= 1.0
    V = np.minimum(1.0, C)
S = np.stack([sbin(idx + j) for j in range(1, K + 1)], 1)
DPm = np.stack([stoprule[K - j][S[:, j - 1]] for j in range(1, K + 1)], 1)
print(f"DP stopping {evalstop(DPm)[0]:+.2f}%  mean delay {evalstop(DPm)[1]:.2f}", flush=True)
