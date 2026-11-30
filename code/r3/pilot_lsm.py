"""R3 pilot (dev only): Longstaff-Schwartz stopping with HistGradientBoosting vs threshold rule.
Both fitted/tuned on the TR blocks before the evaluation window; evaluated on [lo,hi)."""
import numpy as np, sys, pandas as pd, time
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "data" / "r3_eth_w.npz")
b = d["block"]; lo, hi, K = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); TR = int(sys.argv[4]) if len(sys.argv) > 4 else 300_000
FS = sys.argv[5] if len(sys.argv) > 5 else "base"
m = (b >= lo - TR - 600 - 7200 * 3) & (b < hi + K + 2)
B = d["base_fee"][m].astype(float); GU = d["gas_used"][m].astype(float)
lB = np.log(B); N = len(B)
ema = {h: pd.Series(lB).ewm(halflife=h).mean().shift(1).values for h in [2, 4, 8, 16, 32, 64]}
ema2 = {h: pd.Series(lB).ewm(halflife=h).mean().shift(1).values for h in [300, 7200]}
lR = np.log(d["R25w"][m].astype(float) / 1e9 + 1e-3); medR = pd.Series(lR).rolling(20, min_periods=1).median().values
def feats(i):
    cols = [lB[i] - ema[h][i] for h in ema]
    cols += [GU[i - l] for l in range(1, 7)]
    cols += [lB[i] - lB[i - 1], lB[i - 1] - lB[i - 2], lB[i] - lB[i - 4]]
    if FS == "rich":
        cols += [GU[i - l] for l in range(7, 13)]
        cols += [lB[i - l] - lB[i - l - 1] for l in range(2, 7)]
        cols += [lB[i] - ema2[h][i] for h in ema2]
        cols += [lR[i - 1] - medR[i - 1], lR[i - 1] - lR[i - 2]]
    return np.column_stack(cols).astype(np.float32)
def paths(idx):
    return np.stack([lB[idx + j] for j in range(1, K + 1)], 1) - lB[idx + 1][:, None]
st = 600 + 7200 * 3 + TR
tr = np.arange(600 + 7200 * 3, st - K - 2); te = st + np.arange(N - K - 2 - st)
Wtr, Wte = paths(tr), paths(te)
def evalstop(W, sm):
    sm = sm.copy(); sm[:, -1] = True; j = sm.argmax(1); return (1 - np.exp(W[np.arange(len(W)), j]).mean()) * 100, j.mean()
# threshold rule tuned on train window
best = (-9, None)
for h in ema:
    Z = np.stack([lB[tr + j] - ema[h][tr + j] for j in range(1, K + 1)], 1)
    for tau in np.arange(-0.12, 0.051, 0.005):
        s, _ = evalstop(Wtr, Z <= tau)
        if s > best[0]: best = (s, (h, tau))
h, tau = best[1]
Zte = np.stack([lB[te + j] - ema[h][te + j] for j in range(1, K + 1)], 1)
print(f"== {lo}-{hi} K={K} TR={TR} oracle {(1-np.exp(Wte.min(1))).mean()*100:.2f}%  threshold(train-tuned h={h},tau={tau:.3f}) {evalstop(Wte, Zte <= tau)[0]:+.2f}%", flush=True)
# LSM: backward, models per remaining-steps
t0 = time.time()
cost_tr = Wtr[:, -1].copy()          # realized log cost if continuing to the end (relative to B_{t+1})
models = {}
for j in range(K - 2, -1, -1):        # step index j (0-based); stop decision at block t+1+j
    X = feats(tr + 1 + j); y = np.exp(cost_tr - Wtr[:, j])     # continuation cost relative to current price
    mdl = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200)
    mdl.fit(X, y); models[j] = mdl
    stop = mdl.predict(X) >= 1.0
    cost_tr = np.where(stop, Wtr[:, j], cost_tr)
sm = np.zeros_like(Wte, bool)
for j in range(K - 1):
    sm[:, j] = models[j].predict(feats(te + 1 + j)) >= 1.0
s, dl = evalstop(Wte, sm)
print(f"   LSM-HGB FS={FS} {s:+.2f}%  delay {dl:.2f}  fit {time.time()-t0:.0f}s", flush=True)
