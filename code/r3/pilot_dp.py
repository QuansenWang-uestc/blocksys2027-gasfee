"""R3 pilot (dev data only): DP ladder with a Lagrange miss price, oracle-calibrated in-sample.
Model fitted on the 300k blocks before the evaluation window. Not a result."""
import numpy as np, sys, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "data" / "r3_eth_slim.npz")
b = d["block"]; lo, hi, K = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); fmode = sys.argv[4]
NS = int(sys.argv[5]) if len(sys.argv) > 5 else 6
alpha = 0.1; EPS = 1e-3; TR = 300_000
m = (b >= lo - TR - 100) & (b < hi + K + 1)
R25 = d["R"][m, 1].astype(np.float64); BF = d["base_fee"][m].astype(np.float64); GU = d["gas_used"][m].astype(np.float64)
lR = np.log(R25 + EPS)
F = R25 if fmode == "cur" else np.exp(pd.Series(lR).rolling(int(fmode[3:]), min_periods=1).median().values) - EPS
lF = np.log(F + EPS)
med20 = pd.Series(lR).rolling(20, min_periods=1).median().values
reg = np.where(GU < 0.5, 0, np.where(GU < 0.95, 1, 2)); spk = (lR - med20 > 0).astype(int)
S = reg * 2 + spk if NS == 6 else (np.zeros_like(reg) if NS == 1 else reg)
ns = S.max() + 1
start = 100 + TR; n = len(R25) - K - 1 - start
tr = np.arange(100, start - 1)
# transition samples: x = lR_{t+1}-lF_t (inclusion score), y = lF_{t+1}-lF_t, s' = S_{t+1}
x_tr = lR[tr + 1] - lF[tr]; y_tr = lF[tr + 1] - lF[tr]; s_tr = S[tr]; sp_tr = S[tr + 1]
AG = np.arange(-4, 8.0001, 0.05)                 # candidate log offsets
LG = np.arange(-1, 14.0001, 0.1)                  # log lambda grid
tables = np.zeros((len(LG), K + 1, ns))           # a_h(s) for h=1..K
for il, ll in enumerate(LG):
    v = np.full(ns, np.exp(ll))                   # v_0 = lambda (relative units)
    for h in range(1, K + 1):
        vn = np.zeros(ns)
        for s in range(ns):
            xs = x_tr[s_tr == s]; ys = np.exp(y_tr[s_tr == s]); cont = ys * v[sp_tr[s_tr == s]]
            o = np.argsort(xs); xs = xs[o]; cont = cont[o]
            cum_cont_tail = np.concatenate([np.cumsum(cont[::-1])[::-1], [0.0]])
            kk = np.searchsorted(xs, AG, side="right")     # number included at offset a
            cost = (np.exp(AG) * kk + cum_cont_tail[kk]) / len(xs)
            j = cost.argmin(); tables[il, h, s] = AG[j]; vn[s] = cost[j]
        v = vn
idx = start + np.arange(n)
fut = np.stack([R25[idx + 1 + j] for j in range(K)], 1)
bfut = np.stack([BF[idx + 1 + j] for j in range(K)], 1)
Sj = np.stack([S[idx + j] for j in range(K)], 1); lFj = np.stack([lF[idx + j] for j in range(K)], 1)
def bids_for(il):
    A = np.stack([tables[il, K - j][Sj[:, j]] for j in range(K)], 1)
    return np.exp(lFj + A) - EPS
def run(B):
    inc = B >= fut; anyi = inc.any(1); first = np.where(anyi, inc.argmax(1), 0); ii = np.arange(n)
    tip = np.where(anyi, B[ii, first], np.nan)
    return 1 - anyi.mean(), tip, tip + np.where(anyi, bfut[ii, first], np.nan), first
lo_i, hi_i = 0, len(LG) - 1
while hi_i - lo_i > 1:
    mid = (lo_i + hi_i) // 2
    if run(bids_for(mid))[0] > alpha: lo_i = mid
    else: hi_i = mid
for il in [hi_i]:
    mr, tip, tot, first = run(bids_for(il))
    print(f"DP ladder NS={NS} F={fmode} K={K} loglam={LG[il]:.1f} miss={mr:.4f} tip_mean={np.nanmean(tip):.4f} "
          f"tip_med={np.nanmedian(tip):.4f} total_mean={np.nanmean(tot):.4f} offsets(h=K..1,s0)={[round(tables[il,h,0],2) for h in range(K,0,-1)]}", flush=True)
