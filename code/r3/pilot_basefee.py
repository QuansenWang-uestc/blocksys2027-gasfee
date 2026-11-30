"""R3 pilot (dev only): how much base fee can deadline-aware timing save? Oracle bounds + simple rules."""
import numpy as np, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "data" / "r3_eth_w.npz")
b = d["block"]; lo, hi = int(sys.argv[1]), int(sys.argv[2])
m = (b >= lo) & (b < hi + 40)
B = d["base_fee"][m]; GU = d["gas_used"][m].astype(float); n = (m & (b < hi)).sum()
lB = np.log(B)
for K in [3, 5, 10, 25]:
    W = np.stack([lB[1 + j: 1 + j + n] for j in range(K)], 1)     # log base fee of blocks t+1..t+K
    imm = W[:, 0]
    print(f"K={K:2d}  E[logB_t+j - logB_t+1] j=2..K: {np.round((W[:, 1:] - imm[:, None]).mean(0) * 100, 2)} %   "
          f"oracle min saving {(1 - np.exp(W.min(1) - imm)).mean() * 100:.2f}%  last-block saving {(1 - np.exp(W[:, -1] - imm)).mean() * 100:.2f}%")
# conditional mean reversion: by gas used of block t+1 (known after t+1)
d1 = lB[2:n + 2] - lB[1:n + 1]; d2 = lB[3:n + 3] - lB[2:n + 2]
print("corr(dlogB_t+1->t+2, dlogB_t+2->t+3) =", np.corrcoef(d1, d2)[0, 1])
for k in [1, 2, 4, 8]:
    x = lB[k: n + k] - lB[:n]; y = lB[2 * k: n + 2 * k] - lB[k: n + k]
    print(f"lag-{k} increments corr: {np.corrcoef(x, y)[0, 1]:+.3f}")
