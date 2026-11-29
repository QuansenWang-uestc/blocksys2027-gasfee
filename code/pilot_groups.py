"""Dev-only diagnostic: conditional coverage of plain QT (on GBM) across candidate observable partitions."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from core import *
from core import _qt_grouped
from sklearn.ensemble import HistGradientBoostingRegressor
d = load("eth")
tr = split_mask(d, "eth", "train"); dv = split_mask(d, "eth", "dev")
for (p, k, alpha) in [(25, 3, 0.1), (25, 1, 0.1), (50, 1, 0.1), (25, 10, 0.1), (25, 3, 0.05)]:
    Rp = d["reward"][:, d["pcts"].index(p)]; Y = labels(Rp, k); X, ref, names = features(d, p)
    ok = tr & ~np.isnan(Y)
    gbm = HistGradientBoostingRegressor(loss="quantile", quantile=1 - alpha, max_iter=300, random_state=0).fit(X[ok], (u(Y) - ref)[ok])
    f = uinv(ref + gbm.predict(X)); s = u(Y) - u(f)
    okm = ~np.isnan(s)
    q = _qt_grouped(np.nan_to_num(s), okm, np.zeros(len(s), np.int64), 1, alpha, 0.01, k, 0.0)
    cov = (s <= q)
    m = dv & okm
    parts = {
        "gasused3": regimes(d),
        "spike": (u(Rp) - ref > 0).astype(int),
        "spike3": np.digitize(u(Rp) - ref, [-0.5, 0.5]),
        "basetrend": (X[:, names.index("dbase20")] > 0).astype(int),
        "gu20": np.digitize(X[:, names.index("gu20")], [0.45, 0.55]),
        "std20": np.digitize(X[:, names.index("std20")], np.quantile(X[tr, names.index("std20")], [1/3, 2/3])),
    }
    print(f"== p{p} k{k} a{alpha}: overall {cov[m].mean():.4f}")
    for nm, gr in parts.items():
        out = [(int(v), round(float(cov[m & (gr == v)].mean()), 3), round(float((gr[m] == v).mean()), 3)) for v in np.unique(gr[m])]
        print(f"   {nm:10s}", out)
