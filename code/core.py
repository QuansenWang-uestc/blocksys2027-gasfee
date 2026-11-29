"""Core library: labels, features, base predictors, delay-aware online wrappers, metrics.

All fee values are in gwei.  Scores live on a log scale: u(y) = log(y + EPS).
Timing convention: index t = "after block t is sealed".  The label of time t is
Y_t = min_{j=1..k} R^(p)_{t+j}; it matures at time t+k.  Online methods issue their threshold for
time t using only labels of times t' <= t-k.
"""
import os, sys, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / ".pydeps"))
from numba import njit  # noqa: E402

EPS = 1e-3          # gwei, log offset; set per chain by set_chain() (about 1/100 of the median train tip)
EPS_CHAIN = {"eth": 1e-3, "base": 1e-5}


def set_chain(chain):
    global EPS
    EPS = EPS_CHAIN[chain]
QCAP = 12.0         # cap of the log-scale threshold offset when alpha_t <= 0 (exp(12) ~ 1.6e5 x)

SPLITS = {
    "eth": {"train": (18_800_000, 19_100_000), "dev": (19_100_000, 19_426_587), "test": (19_426_587, None)},
    "base": {"train": (57_585_600, 57_585_600 + 432_000), "dev": (57_585_600 + 432_000, 57_585_600 + 604_800),
             "test": (57_585_600 + 604_800, None)},
}


def to_wei_up(c):
    """Round a tip in gwei up to an integer number of wei (tips are integers on chain); returns gwei."""
    c = np.asarray(c, dtype=np.float64)
    return np.maximum(np.ceil(c * 1e9 - 1e-6), 0.0) / 1e9


def u(y):
    return np.log(np.asarray(y) + EPS)


def uinv(v):
    return np.maximum(np.exp(v) - EPS, 0.0)


SNEG = -1e9   # score of a zero label: a zero label is covered by any tip (c >= 0 = Y)


def score(Y, f):
    """Log-ratio score s = log(Y+eps) - log(f+eps); Y = 0 maps to SNEG so that coverage in score space
    (s <= q) matches inclusion in fee space (c >= Y) exactly; NaN where the label is unknown."""
    s = np.where(Y > 0, u(np.where(Y > 0, Y, 1.0)) - u(f), SNEG)
    return np.where(np.isnan(Y), np.nan, s)


def load(chain):
    d = dict(np.load(ROOT / "data" / f"{chain}_fees.npz"))
    d["pcts"] = list(d["pcts"])
    return d


def split_mask(d, chain, name):
    lo, hi = SPLITS[chain][name]
    b = d["block"]
    m = b >= lo
    if hi is not None:
        m &= b < hi
    return m


def labels(Rp, k):
    """Y_t = min_{j=1..k} R_{t+j}; NaN where not available."""
    n = len(Rp)
    Y = np.full(n, np.nan)
    w = np.lib.stride_tricks.sliding_window_view(Rp[1:], k).min(axis=1)
    Y[: len(w)] = w
    return Y


def spike(d, p, ref=None):
    """Tip-spike indicator: current R^(p)_t above its 20-block rolling median (observable at t)."""
    lp = pd.Series(u(d["reward"][:, d["pcts"].index(p)]))
    if ref is None:
        ref = lp.rolling(20, min_periods=1).median().values
    return (lp.values - ref > 0).astype(np.int64)


def groups6(d, p):
    """Proposed partition: base-fee direction regime (3) x tip-spike indicator (2)."""
    return regimes(d) * 2 + spike(d, p)


def regimes(d):
    """EIP-1559 base-fee direction regime from the last block's gasUsedRatio (observable at t).
    0: below target (base fee falls), 1: above target, not full, 2: (nearly) full block."""
    g = d["gas_used"]
    return np.where(g < 0.5, 0, np.where(g < 0.95, 1, 2)).astype(np.int64)


def features(d, p):
    """Scale-free features observable after block t; returns (X, ref) where ref is the log reference level."""
    P = d["pcts"]; R = d["reward"]
    lp = pd.Series(u(R[:, P.index(p)]))
    ref = lp.rolling(20, min_periods=1).median().values
    cols = {}
    for q in [10, 25, 50, 75, 90]:
        cols[f"lq{q}"] = u(R[:, P.index(q)]) - ref
    for w in [5, 20, 100, 500]:
        cols[f"mean{w}"] = lp.rolling(w, min_periods=1).mean().values - ref
    for w in [5, 20, 100]:
        cols[f"min{w}"] = lp.rolling(w, min_periods=1).min().values - ref
        cols[f"max{w}"] = lp.rolling(w, min_periods=1).max().values - ref
    cols["std20"] = lp.rolling(20, min_periods=2).std().fillna(0).values
    cols["std100"] = lp.rolling(100, min_periods=2).std().fillna(0).values
    for w in [100, 500]:
        cols[f"q90_{w}"] = lp.rolling(w, min_periods=1).quantile(0.9).values - ref
    gu = pd.Series(d["gas_used"])
    cols["gu"] = gu.values
    cols["gu5"] = gu.rolling(5, min_periods=1).mean().values
    cols["gu20"] = gu.rolling(20, min_periods=1).mean().values
    lb = pd.Series(np.log(d["next_base"]))
    cols["dbase1"] = np.log(d["next_base"]) - np.log(d["base_fee"])
    cols["dbase20"] = lb.values - lb.shift(20).bfill().values
    cols["base_rel100"] = lb.values - lb.rolling(100, min_periods=1).mean().values
    cols["ref_minus_base"] = ref - lb.values   # tip level relative to base fee (scale-free ratio)
    X = np.column_stack(list(cols.values())).astype(np.float32)
    return X, ref, list(cols.keys())


# ---------------------------------------------------------------- base predictors (raw tips, gwei)
def geth_style(d, blocks=20, pct=60):
    """Geth default oracle approximated from feeHistory: per block take the 1st/2nd/5th reward percentiles
    as the 'lowest tips' samples (tips < 2 wei ignored), pool over the last `blocks` blocks, take `pct`."""
    P = d["pcts"]; R = d["reward"]
    S = R[:, [P.index(1), P.index(2), P.index(5)]].copy()
    S[S < 2e-9] = np.nan
    n = len(S); out = np.full(n, np.nan)
    for a in range(0, n, 500_000):
        b = min(n, a + 500_000)
        lo = max(0, a - blocks + 1)
        win = np.lib.stride_tricks.sliding_window_view(S[lo:b], (blocks, 3))[:, 0].reshape(-1, blocks * 3)
        vals = np.nanpercentile(win, pct, axis=1, method="lower")
        out[lo + blocks - 1: b] = vals
    out[: blocks - 1] = out[blocks - 1]
    return np.nan_to_num(out, nan=0.0)


def ema_tip(d, p, halflife=10):
    lp = pd.Series(u(d["reward"][:, d["pcts"].index(p)]))
    return uinv(lp.ewm(halflife=halflife).mean().values)


def rolling_label_quantile(Y, k, level, W):
    """(level) empirical quantile of the last W matured labels (labels of times <= t-k)."""
    s = pd.Series(Y).shift(k)
    return s.rolling(W, min_periods=50).quantile(level, interpolation="higher").bfill().values


# ---------------------------------------------------------------- online wrappers (numba)
@njit(cache=True)
def _tip_wei(logf, q, eps):
    x = (np.exp(logf + q) - eps) * 1e9
    v = np.ceil(x - 1e-6)
    return v if v > 0.0 else 0.0


@njit(cache=True)
def _qt_grouped(logf, Yw, ok, g, ng, alpha, eta, k, q0, eps):
    """Delay-aware quantile tracking per group (log-offset q added to log(f+eps)).
    Issued tip at time t: c_t = ceil_wei(exp(log(f_t+eps) + q_{g_t}) - eps).  Feedback for time t-k:
    err = 1{c_{t-k} < Y_{t-k}} (exact integer-wei comparison) updates group g_{t-k}.  Returns tips in wei."""
    n = len(logf)
    q = np.full(ng, q0)
    out = np.empty(n)
    for t in range(n):
        tt = t - k
        if tt >= 0 and ok[tt]:
            err = 1.0 if out[tt] < Yw[tt] else 0.0
            q[g[tt]] += eta * (err - alpha)
        out[t] = _tip_wei(logf[t], q[g[t]], eps)
    return out


@njit(cache=True)
def _qt_state_at(logf, Yw, ok, g, ng, alpha, eta, k, q0, eps, t_s):
    """Same recursion as _qt_grouped; returns (state before processing the feedback at time t_s, final state,
    number of feedback items processed per group from t_s on)."""
    n = len(logf)
    q = np.full(ng, q0); qa = q.copy(); cnt = np.zeros(ng, np.int64)
    out = np.empty(n)
    for t in range(n):
        if t == t_s:
            qa = q.copy()
        tt = t - k
        if tt >= 0 and ok[tt]:
            err = 1.0 if out[tt] < Yw[tt] else 0.0
            q[g[tt]] += eta * (err - alpha)
            if t >= t_s:
                cnt[g[tt]] += 1
        out[t] = _tip_wei(logf[t], q[g[t]], eps)
    return qa, q, cnt


@njit(cache=True)
def _sorted_insert(win, m, x):
    i = np.searchsorted(win[:m], x)
    win[i + 1: m + 1] = win[i: m].copy()
    win[i] = x


@njit(cache=True)
def _sorted_remove(win, m, x):
    i = np.searchsorted(win[:m], x)
    win[i: m - 1] = win[i + 1: m].copy()


@njit(cache=True)
def _wquant(win, m, a):
    """(1-a) conformal quantile of the window.  A tip cannot be infinite, so the 'infinite' set of ACI
    (a <= 0 or rank > m) is capped at the largest score in the window; a >= 1 gives the empty set
    (lowest possible threshold)."""
    if m == 0:
        return 0.0
    if a >= 1.0:
        return -1e9
    if a <= 0.0:
        return win[m - 1]
    r = int(np.ceil((1.0 - a) * (m + 1)))
    if r > m:
        return win[m - 1]
    if r < 1:
        r = 1
    return win[r - 1]


@njit(cache=True)
def _aci_grouped(s, logf, Yw, g, ng, alpha, gamma, k, W, init_scores, init_groups, eps):
    """Delay-aware ACI (Gibbs & Candes 2021) with per-group alpha_t and per-group sliding windows of the
    last W matured scores.  ng = 1 gives plain ACI.  err is exact inclusion failure of the issued tip.
    Returns tips in wei."""
    n = len(s)
    wins = np.empty((ng, W + 1))
    fifo = np.empty((ng, W))
    head = np.zeros(ng, np.int64); cnt = np.zeros(ng, np.int64)
    a = np.full(ng, alpha)
    for j in range(len(init_scores)):
        gg = init_groups[j]; x = init_scores[j]
        if cnt[gg] == W:
            old = fifo[gg, head[gg]]
            _sorted_remove(wins[gg], cnt[gg], old); cnt[gg] -= 1
        _sorted_insert(wins[gg], cnt[gg], x); cnt[gg] += 1
        fifo[gg, head[gg]] = x; head[gg] = (head[gg] + 1) % W
    out = np.empty(n)
    for t in range(n):
        tt = t - k
        if tt >= 0:
            gg = g[tt]; x = s[tt]
            err = 1.0 if out[tt] < Yw[tt] else 0.0
            a[gg] += gamma * (alpha - err)
            if cnt[gg] == W:
                old = fifo[gg, head[gg]]
                _sorted_remove(wins[gg], cnt[gg], old); cnt[gg] -= 1
            _sorted_insert(wins[gg], cnt[gg], x); cnt[gg] += 1
            fifo[gg, head[gg]] = x; head[gg] = (head[gg] + 1) % W
        gt = g[t]
        qv = _wquant(wins[gt], cnt[gt], a[gt])
        out[t] = _tip_wei(logf[t], min(max(qv, -QCAP_), QCAP_), eps)
    return out


QCAP_ = QCAP


@njit(cache=True)
def _dtaci(s, logf, Yw, alpha, gammas, k, W, init_scores, sigma, eta, seed, eps):
    """Delay-aware DtACI (Gibbs & Candes 2024, Alg. 1) with a sliding window of W matured scores.
    beta for a matured score is computed against the window at feedback time.  Returns tips in wei."""
    np.random.seed(seed)
    n = len(s); K = len(gammas)
    win = np.empty(W + 1); fifo = np.empty(W); head = 0; cnt = 0
    for j in range(len(init_scores)):
        x = init_scores[j]
        if cnt == W:
            _sorted_remove(win, cnt, fifo[head]); cnt -= 1
        _sorted_insert(win, cnt, x); cnt += 1
        fifo[head] = x; head = (head + 1) % W
    a = np.full(K, alpha); w = np.ones(K)
    chist = np.empty((n, K)); ahist = np.empty((n, K))
    out = np.empty(n)
    for t in range(n):
        tt = t - k
        if tt >= 0:
            x = s[tt]
            nless = np.searchsorted(win[:cnt], x)
            beta = 1.0 - nless / (cnt + 1.0)
            wsum = 0.0
            for i in range(K):
                diff = beta - ahist[tt, i]
                loss = alpha * diff - min(0.0, diff)
                w[i] = w[i] * np.exp(-eta * loss)
                wsum += w[i]
            for i in range(K):
                w[i] = (1 - sigma) * w[i] / wsum + sigma / K
            for i in range(K):
                err = 1.0 if chist[tt, i] < Yw[tt] else 0.0
                a[i] = a[i] + gammas[i] * (alpha - err)
            if cnt == W:
                _sorted_remove(win, cnt, fifo[head]); cnt -= 1
            _sorted_insert(win, cnt, x); cnt += 1
            fifo[head] = x; head = (head + 1) % W
        for i in range(K):
            ahist[t, i] = a[i]
            qv = _wquant(win, cnt, a[i])
            chist[t, i] = _tip_wei(logf[t], min(max(qv, -QCAP_), QCAP_), eps)
        r = np.random.random() * w.sum(); c = 0.0; pick = K - 1
        for i in range(K):
            c += w[i]
            if r <= c:
                pick = i; break
        out[t] = chist[t, pick]
    return out


def dtaci_params(alpha, I=500, K=8):
    sigma = 1.0 / (2 * I)
    eta = np.sqrt(3.0 / I) * np.sqrt((np.log(K * I) + 2) / ((1 - alpha) ** 2 * alpha ** 2))
    return sigma, eta


GAMMAS = np.array([0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128])


# ---------------------------------------------------------------- metrics
def evaluate(c, Y, mask, alpha, g=None, quarter=None, win=300, extra=None):
    """c: recommended tips (gwei), Y: labels. mask: evaluation rows (labels known).
    extra: dict name -> integer partition array; per-cell coverage and max |gap| are reported."""
    m = mask & ~np.isnan(Y)
    cc, yy = c[m], Y[m]
    cov = np.rint(cc * 1e9) >= np.rint(yy * 1e9)          # exact comparison in integer wei
    res = {"n": int(m.sum()), "coverage": float(cov.mean()), "gap": float(cov.mean() - (1 - alpha)),
           "mean_tip": float(cc.mean()), "median_tip": float(np.median(cc)),
           "mean_excess": float(np.maximum(cc - yy, 0).mean()),
           "median_ratio": float(np.median((cc + EPS) / (yy + EPS))),
           "pinball_log": float(np.mean(pinball(u(yy), u(cc), 1 - alpha)))}
    if g is not None:
        gg = g[m]
        res["regime_cov"] = {int(r): float(cov[gg == r].mean()) for r in np.unique(gg)}
        res["regime_n"] = {int(r): int((gg == r).sum()) for r in np.unique(gg)}
        res["max_regime_gap"] = max(abs(v - (1 - alpha)) for v in res["regime_cov"].values())
    if quarter is not None:
        qq = quarter[m]
        res["quarter_cov"] = {str(r): float(cov[qq == r].mean()) for r in np.unique(qq)}
        res["max_quarter_gap"] = max(abs(v - (1 - alpha)) for v in res["quarter_cov"].values())
    if extra is not None:
        for nm, part in extra.items():
            pp = part[m]; vals = np.unique(pp)
            cv = {int(v): float(cov[pp == v].mean()) for v in vals}
            res[nm + "_cov"] = cv
            res[nm + "_n"] = {int(v): int((pp == v).sum()) for v in vals}
            res[nm + "_maxgap"] = max(abs(x - (1 - alpha)) for x in cv.values())
    nw = len(cov) // win
    wc = cov[: nw * win].reshape(nw, win).mean(axis=1)
    res["window_fail"] = float((wc < (1 - alpha) - 0.10).mean())
    res["window_cov_p05"] = float(np.quantile(wc, 0.05))
    return res


def pinball(y, q, level):
    d = y - q
    return np.where(d >= 0, level * d, (level - 1) * d)


def cfg_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
