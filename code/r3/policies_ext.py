"""POST-HOC: additional broadcast-time baselines. Written after the confirmatory runs;
the frozen policies.py is not modified. All baselines share the planning cost, tip rule and per-horizon calibrators,
and are fitted on the same matured training window as Ebb.

lsm_lin   Longstaff-Schwartz with standardized linear (ridge) regression on the same features (classic LSMC).
gasrule   broadcast at the first step whose previous block used at most a fraction g of its gas target (g tuned).
gas_ema   broadcast at the first step with EMA deviation <= tau AND previous-block gas ratio <= g (h from the threshold fit).
thr_step  EMA threshold rule with a separate threshold tau_j per step, tuned backwards (h tuned).
forecast  forecast-then-stop: gradient boosting predicts min_{i>j} C_i / C_j from the same features; broadcast iff >= 1."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from policies import step_costs, first_true, EMA_H

TAUS = np.arange(-0.15, 0.0501, 0.005)


def _ema(A, h, cache={}):
    key = (id(A), h)
    if key not in cache:
        cache[key] = pd.Series(A["lB"]).ewm(halflife=h).mean().shift(1).values
    return cache[key]


def _rel_cost(C, j):
    return (C[np.arange(len(C)), j - 1] / C[:, 0]).mean()


# ---------------------------------------------------------------- LSM with linear regression
def fit_lsm_lin(A, feat, s_tr, K, delta, ridge=1.0):
    C = step_costs(A, s_tr, K, delta); cont = C[:, -1].copy(); models = {}
    for j in range(K - 1, 0, -1):
        X = np.nan_to_num(feat(s_tr + j)); y = cont / C[:, j - 1]
        mdl = make_pipeline(StandardScaler(), Ridge(alpha=ridge)).fit(X, y); models[j] = mdl
        stop = mdl.predict(X) >= 1.0
        cont = np.where(stop, C[:, j - 1], cont)
    return models


def apply_models(feat, models, s, K):
    M = np.zeros((len(s), K), bool)
    for j in range(1, K):
        M[:, j - 1] = models[j].predict(np.nan_to_num(feat(s + j))) >= 1.0
    return first_true(M)


# ---------------------------------------------------------------- gas-used rules
def fit_gasrule(A, s_tr, K, delta):
    C = step_costs(A, s_tr, K, delta); GU = A["gas_used"].astype(np.float64)
    G = np.stack([GU[s_tr + j - 1] for j in range(1, K + 1)], 1); best = (np.inf, None)
    for g in np.arange(0.0, 1.0001, 0.02):
        c = _rel_cost(C, first_true(G <= g))
        if c < best[0]:
            best = (c, float(g))
    return best[1]


def apply_gasrule(A, s, K, g):
    GU = A["gas_used"].astype(np.float64)
    return first_true(np.stack([GU[s + j - 1] <= g for j in range(1, K + 1)], 1))


def fit_gas_ema(A, s_tr, K, delta, h):
    C = step_costs(A, s_tr, K, delta); GU = A["gas_used"].astype(np.float64); e = _ema(A, h); lB = A["lB"]
    G = np.stack([GU[s_tr + j - 1] for j in range(1, K + 1)], 1)
    Z = np.stack([lB[s_tr + j] - e[s_tr + j] for j in range(1, K + 1)], 1); best = (np.inf, None)
    for g in np.arange(0.0, 1.0001, 0.05):
        for tau in TAUS:
            c = _rel_cost(C, first_true((Z <= tau) & (G <= g)))
            if c < best[0]:
                best = (c, (h, float(tau), float(g)))
    return best[1]


def apply_gas_ema(A, s, K, prm):
    h, tau, g = prm; GU = A["gas_used"].astype(np.float64); e = _ema(A, h); lB = A["lB"]
    M = np.stack([(lB[s + j] - e[s + j] <= tau) & (GU[s + j - 1] <= g) for j in range(1, K + 1)], 1)
    return first_true(M)


# ---------------------------------------------------------------- step-dependent threshold
def fit_thr_step(A, s_tr, K, delta):
    C = step_costs(A, s_tr, K, delta); lB = A["lB"]; best = (np.inf, None); n = len(C)
    for h in EMA_H:
        e = _ema(A, h)
        Z = np.stack([lB[s_tr + j] - e[s_tr + j] for j in range(1, K + 1)], 1)
        cont = C[:, -1].copy(); taus = {}
        for j in range(K - 1, 0, -1):
            now = C[:, j - 1]; bj = (np.inf, None)
            for tau in TAUS:
                c = np.where(Z[:, j - 1] <= tau, now, cont).sum()
                if c < bj[0]:
                    bj = (c, float(tau))
            taus[j] = bj[1]; cont = np.where(Z[:, j - 1] <= taus[j], now, cont)
        val = (cont / C[:, 0]).mean()
        if val < best[0]:
            best = (val, (h, taus))
    return best[1]


def apply_thr_step(A, s, K, prm):
    h, taus = prm; e = _ema(A, h); lB = A["lB"]
    M = np.zeros((len(s), K), bool)
    for j in range(1, K):
        M[:, j - 1] = lB[s + j] - e[s + j] <= taus[j]
    return first_true(M)


# ---------------------------------------------------------------- forecast-then-stop
def fit_forecast(A, feat, s_tr, K, delta, seed=0):
    C = step_costs(A, s_tr, K, delta); models = {}
    for j in range(1, K):
        X = feat(s_tr + j); y = C[:, j:].min(1) / C[:, j - 1]
        models[j] = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
                                                  min_samples_leaf=200, random_state=seed).fit(X, y)
    return models
