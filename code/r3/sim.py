"""Round 3 online simulator: deadline-constrained EIP-1559 fee policies with an online deadline calibrator.

Timing: decision t = "after block t is sealed", deadline K blocks (must be included in t+1..t+K).
At step j (1..K) the base fee of block t+j is known (EIP-1559 next-base rule). A broadcast rule chooses the step j*
at which the tx is broadcast. Tip c = ceil_wei(exp(lF[t+j*-1] + delta[K-j*+1] + theta_t) - eps), maxFee generous.
The tx is included in the first block i in [t+j*, t+K] with c >= p25 tip of block i (competitive-inclusion proxy),
paying base_i + c per gas. theta_t is updated by delayed quantile tracking on the miss indicator:
theta <- theta + eta * (miss_{t-K} - alpha), using only decisions whose deadline has passed.
"""
import numpy as np, pandas as pd, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / ".pydeps"))
from numba import njit

EPS = 1e-3  # gwei


def load(path, pct=25):
    """pct: reward percentile used as the competitive-inclusion threshold (and for the base tip predictor)."""
    d = np.load(path)
    A = {k: d[k] for k in d.files}
    A["Rw"] = A[f"R{pct}w"].astype(np.float64)
    A["R25"] = A["Rw"] / 1e9   # name kept for compatibility: the threshold percentile series in gwei
    A["lB"] = np.log(A["base_fee"].astype(np.float64))
    A["lF"] = np.log(pd.Series(A["R25"]).rolling(20, min_periods=1).median().values + EPS)
    return A


def horizon_offsets(A, tr, K, alpha):
    """delta[h] (h=1..K): (1-alpha) quantile on train of log(min_{i<=h} R25_{s+i} + eps) - lF[s] (s = broadcast block - 1)."""
    lR = np.log(A["R25"] + EPS); lF = A["lF"]
    delta = np.zeros(K + 1)
    for h in range(1, K + 1):
        m = np.min(np.stack([lR[tr + i] for i in range(1, h + 1)], 1), 1)
        delta[h] = np.quantile(m - lF[tr], 1 - alpha)
    return delta


@njit(cache=True)
def _simulate(idx, jstar, lF, R25w, base, delta, K, alpha, eta, theta0, eps, cap, per_h):
    n = len(idx)
    miss = np.zeros(n, np.int8); paid_tip = np.full(n, np.nan); paid_base = np.full(n, np.nan); incl = np.full(n, -1, np.int64)
    thetas = np.empty(n)
    th = np.full(K + 1, theta0)          # th[h]: calibrator for remaining horizon h (per_h) or th[0] shared
    for t in range(n):
        tt = t - K                      # deadline of decision tt has passed when decision t is made
        if tt >= 0:
            g = (K - jstar[tt] + 1) if per_h else 0
            th[g] += eta * (miss[tt] - alpha)
            if th[g] > cap:
                th[g] = cap
            if th[g] < -cap:
                th[g] = -cap
        s = idx[t]; j = jstar[t]
        h = K - j + 1
        theta = th[h] if per_h else th[0]
        thetas[t] = theta
        c = np.ceil((np.exp(lF[s + j - 1] + delta[t, h] + theta) - eps) * 1e9 - 1e-6)
        if c < 0:
            c = 0.0
        got = -1
        for i in range(j, K + 1):
            if c >= R25w[s + i]:
                got = i
                break
        if got < 0:
            miss[t] = 1
            paid_tip[t] = c / 1e9; paid_base[t] = base[s + K + 1]   # rebroadcast right after the deadline
        else:
            incl[t] = got; paid_tip[t] = c / 1e9; paid_base[t] = base[s + got]
    return miss, paid_tip, paid_base, incl, thetas


def simulate(A, idx, jstar, delta, K, alpha, eta, theta0=0.0, cap=12.0, per_h=True):
    """delta: (n, K+1) per-decision horizon offsets. Missed decisions are charged base_{t+K+1} + c."""
    return _simulate(idx.astype(np.int64), jstar.astype(np.int64), A["lF"], A["Rw"],
                     A["base_fee"].astype(np.float64), delta, K, alpha, eta, theta0, EPS, cap, per_h)


def summarize(out):
    miss, tip, bf, incl, th = out
    tot = tip + bf
    return {"miss": float(miss.mean()), "tip_mean": float(np.mean(tip)), "base_mean": float(np.mean(bf)),
            "cost_mean": float(np.mean(tot)), "delay_mean": float(np.mean(incl[incl > 0]))}
