"""Round 3: broadcast-time (stopping) policies for deadline-constrained EIP-1559 transactions.
All policies output jstar[t] in 1..K = the step at which the tx is broadcast (block t+jstar is the first block it can enter).
Fitting uses only decisions whose whole deadline window lies before the refit point (matured data)."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

EMA_H = [2, 4, 8, 16, 32, 64]
LONG_H = [300, 7200]


class Feat:
    def __init__(self, A, rich=True):
        lB = A["lB"]; self.lB = lB; self.GU = A["gas_used"].astype(np.float64); self.rich = rich
        self.ema = {h: pd.Series(lB).ewm(halflife=h).mean().shift(1).values for h in EMA_H + LONG_H}
        lR = np.log(A["R25"] + 1e-3); self.lR = lR
        self.medR = pd.Series(lR).rolling(20, min_periods=1).median().values

    def __call__(self, i):
        lB, GU = self.lB, self.GU
        cols = [lB[i] - self.ema[h][i] for h in EMA_H]
        cols += [GU[i - l] for l in range(1, 7)]
        cols += [lB[i] - lB[i - 1], lB[i - 1] - lB[i - 2], lB[i] - lB[i - 4]]
        if self.rich:
            cols += [GU[i - l] for l in range(7, 13)]
            cols += [lB[i - l] - lB[i - l - 1] for l in range(2, 7)]
            cols += [lB[i] - self.ema[h][i] for h in LONG_H]
            cols += [self.lR[i - 1] - self.medR[i - 1], self.lR[i - 1] - self.lR[i - 2]]
        return np.column_stack(cols).astype(np.float32)


def step_costs(A, s, K, delta):
    """Planning cost of broadcasting at step j (inclusion assumed at block s+j): base_{s+j} + planned tip; n x K."""
    B = A["base_fee"].astype(np.float64); lF = A["lF"]
    return np.stack([B[s + j] + np.exp(lF[s + j - 1] + delta[K - j + 1]) - 1e-3 for j in range(1, K + 1)], 1)


def first_true(M):
    M = M.copy(); M[:, -1] = True
    return M.argmax(1) + 1


def immediate(n, K):
    return np.ones(n, np.int64)


def dip_rule(A, s, K):
    lB = A["lB"]
    M = np.stack([lB[s + j] < lB[s + j - 1] for j in range(1, K + 1)], 1)
    return first_true(M)


def fit_threshold(A, s_tr, K, delta):
    C = step_costs(A, s_tr, K, delta); lB = A["lB"]; F = Feat.__new__(Feat)
    best = (np.inf, None)
    ema = {h: pd.Series(lB).ewm(halflife=h).mean().shift(1).values for h in EMA_H}
    for h in EMA_H:
        Z = np.stack([lB[s_tr + j] - ema[h][s_tr + j] for j in range(1, K + 1)], 1)
        for tau in np.arange(-0.15, 0.0501, 0.005):
            j = first_true(Z <= tau)
            c = (C[np.arange(len(C)), j - 1] / C[:, 0]).mean()
            if c < best[0]:
                best = (c, (h, float(tau)))
    return best[1]


def apply_threshold(A, s, K, params, ema_cache={}):
    h, tau = params; lB = A["lB"]
    key = (id(A), h)
    if key not in ema_cache:
        ema_cache[key] = pd.Series(lB).ewm(halflife=h).mean().shift(1).values
    e = ema_cache[key]
    Z = np.stack([lB[s + j] - e[s + j] for j in range(1, K + 1)], 1)
    return first_true(Z <= tau)


def fit_lsm(A, feat, s_tr, K, delta, max_iter=100, seed=0):
    """Least-squares Monte Carlo (Longstaff-Schwartz) with gradient-boosted continuation-value regressors.
    Model j predicts E[cost of continuing optimally | features at block s+j] / cost of broadcasting now."""
    C = step_costs(A, s_tr, K, delta)
    cont = C[:, -1].copy(); models = {}
    for j in range(K - 1, 0, -1):          # steps K-1..1
        X = feat(s_tr + j); y = cont / C[:, j - 1]
        mdl = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.1, max_leaf_nodes=31,
                                            min_samples_leaf=200, random_state=seed)
        mdl.fit(X, y); models[j] = mdl
        stop = mdl.predict(X) >= 1.0
        cont = np.where(stop, C[:, j - 1], cont)
    return models


def apply_lsm(feat, models, s, K):
    M = np.zeros((len(s), K), bool)
    for j in range(1, K):
        M[:, j - 1] = models[j].predict(feat(s + j)) >= 1.0
    return first_true(M)


def oracle(A, s, K, delta):
    C = step_costs(A, s, K, delta)
    return C.argmin(1) + 1


def fit_lsm_cls(A, feat, s_tr, K, delta, max_iter=100, seed=0):
    """Cost-sensitive classification variant of LSM: at each step (backward), label = 1{realized continuation cost >= cost now},
    weight = |continuation - now| / now; broadcast iff P(label=1) >= 0.5. Minimizes the empirical decision cost directly."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    C = step_costs(A, s_tr, K, delta)
    cont = C[:, -1].copy(); models = {}
    for j in range(K - 1, 0, -1):
        X = feat(s_tr + j); now = C[:, j - 1]
        y = (cont >= now).astype(np.int8); w = np.abs(cont - now) / now + 1e-9
        mdl = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.1, max_leaf_nodes=31,
                                             min_samples_leaf=200, random_state=seed)
        mdl.fit(X, y, sample_weight=w); models[j] = mdl
        stop = mdl.predict_proba(X)[:, 1] >= 0.5
        cont = np.where(stop, now, cont)
    return models


def apply_lsm_cls(feat, models, s, K):
    M = np.zeros((len(s), K), bool)
    for j in range(1, K):
        M[:, j - 1] = models[j].predict_proba(feat(s + j))[:, 1] >= 0.5
    return first_true(M)
