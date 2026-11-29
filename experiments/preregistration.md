# Preregistration (written 2026-11-19 ~15:50 CST, before any method was run on any split)

## Problem and target
- After block t is sealed, a wallet must choose a priority fee (tip) c_t for a transaction that should
  be included within the next k blocks (t+1..t+k).
- Without mempool data, inclusion is approximated from public `eth_feeHistory` data. R^(p)_b is the p-th
  gas-weighted percentile of effective priority fees of block b (field `reward`). The label is
  Y_t = min_{j=1..k} R^(p)_{t+j}, and the transaction counts as "competitively included within k blocks"
  if c_t >= Y_t (its tip would rank at or above the cheapest p% of the gas of at least one of the next k blocks).
  This is a proxy and the paper must say so.
- Y_t is only known after block t+k (delayed feedback of k blocks); every online method must only use
  labels with t' + k <= t.
- Settings: p in {25, 50}; k in {1, 3, 10}; target inclusion 1-alpha in {0.80, 0.90, 0.95}.
  Primary cell: p = 25, k = 3, 1-alpha = 0.90. p = 50 is a sensitivity analysis.

## Data and splits (fixed now)
- Ethereum mainnet `eth_feeHistory`, 18 reward percentiles, blocks 18,800,000 - ~26,446,000.
  Train: [18,800,000, 19,100,000) (base predictors are fitted here, frozen afterwards).
  Dev:   [19,100,000, 19,426,587) (ends at the Dencun fork block; all tuning and design decisions).
  Test:  [19,426,587, end) (~2.7 years; run once after the design is frozen).
- Base L2 (secondary chain): blocks 57,585,600 - ~59,400,000 (~42 days, 2 s blocks).
  Train = first 10 days (432,000 blocks), dev = next 4 days (172,800 blocks), test = the rest.
  Hyperparameters on Base are tuned on Base dev with the same grids as on Ethereum.
- Raw responses are cached (gzip JSON with endpoint and fetch time); provider consistency was
  checked on 3 chunks across 6 providers (results/provider_check_eth.txt).

## Methods
Raw (not target-aware or not adaptive) baselines:
1. Geth-style oracle: 60th percentile of the low tips of the last 20 blocks (approximated from the
   1st/2nd/5th reward percentiles of each block; tips < 2 wei ignored), as in geth's default
   gas price oracle (percentile 60, 20 blocks). Not tuned to alpha.
2. Constant tip: the (1-alpha) empirical quantile of Y over train+dev (a fixed tip set before Dencun).
3. Last-block percentile R^(p)_t (a common wallet heuristic).
4. Rolling empirical quantile: (1-alpha) quantile of the last W matured labels (W tuned on dev).
5. Static quantile models fitted on train at level 1-alpha: linear quantile regression and
   gradient-boosted quantile trees (sklearn HistGradientBoostingRegressor, loss="quantile").
6. Split conformal: GBM + residual quantile calibrated on dev, then frozen.
Online conformal wrappers (all on log-scale scores s_t = log(Y_t+eps) - log(f_t+eps), eps = 0.001 gwei,
all delay-aware):
7. ACI (Gibbs & Candes 2021) with a sliding window of matured scores; gamma tuned on dev.
8. DtACI (Gibbs & Candes 2024), candidate gammas {0.001,...,0.128}, sigma and eta from the paper
   (|I| = 500); randomised expert choice, 5 seeds.
9. Quantile tracking (QT, P-control of Angelopoulos, Candes & Tibshirani 2023); step size tuned on dev.
10. Proposed: regime-conditional, delay-aware online calibration. Separate trackers per observable
    congestion regime (EIP-1559 base-fee direction from the last gasUsedRatio, possibly crossed with a
    tip-spike indicator). Engine (QT vs ACI) and regime definition are chosen on dev only.
Pluggability: the best wrapper is also applied to base predictors 1, 3 and EMA.

## Metrics (test split, computed once)
- Realised inclusion rate and its gap to 1-alpha (overall).
- Max |gap| over calendar quarters and over the three base-fee regimes (conditional validity).
- Local validity: share of disjoint 300-block (~1 h) windows with inclusion < 1-alpha-0.10.
- Cost: mean recommended tip (gwei), mean excess tip max(c-Y,0) (gwei), median c/Y.
- Pinball (quantile) loss in log space at level 1-alpha.
- Uncertainty: moving-block bootstrap over days (1000 resamples) for paired differences; Holm correction
  over the comparisons of the proposed method with each online baseline.

## Hypotheses and decision rule (checked on dev in the pilot)
H1 (validity): every online wrapper keeps |overall gap| <= 1 pp on test, while at least one raw baseline
   misses its target by > 5 pp in some quarter.
H2 (conditional validity, main claim): compared with plain ACI/QT on the same base predictor, the
   proposed method reduces the max per-regime |gap| by >= 50% (relative) with <= 5% higher mean tip.
H3 (pluggability): wrapping any base predictor reaches the target; better base predictors give lower cost.
Go rule on dev (primary cell): proposed max per-regime |gap| <= 2 pp and smaller than both ACI and QT,
   overall |gap| <= 1 pp, mean tip within +5% of the cheaper of ACI/QT. Up to 2 design revisions on dev;
   otherwise switch to an analysis framing (validity of heuristics vs. online calibration) and report.

## Deviations recorded after preregistration (honest log)
1. (16:00) Code test on Base: to test the full runner end to end, the Base primary cell was run on all Base
   splits, including the Base test split. Two problems surfaced, both correctness issues and not design choices:
   (a) the online trackers counted a miss when the recommended tip was clipped to 0 for a zero label, while the
   evaluation (correctly) counted c >= Y = 0 as included; (b) floating-point ties at atoms of the label
   distribution (e.g. exactly 0.001 gwei) made the tracker and the evaluation disagree. Fix: tips are rounded up
   to whole wei and both the trackers and the evaluation use the same exact integer-wei comparison; zero labels
   get score -inf. The pre-fix outputs are kept in results/pilot/. The Ethereum test split had not been run.
2. (16:10) Base block time: headers show 0.2 s blocks in this window (1,000 blocks per 200 s), not 2 s as
   assumed. The preregistered block-count splits are kept (432,000 / 172,800 / rest), which correspond to about
   1.0 / 0.4 / 2.8 days. The per-period metric on Base uses 6-hour bins instead of weeks; bootstrap units are hours.
3. epsilon (log offset) is chain specific (about 1% of the median train tip): 1e-3 gwei on Ethereum,
   1e-5 gwei on Base, because Base tips are about 100x smaller. Fixed before any Ethereum test run.
4. Window size of ACI/DtACI fixed to W = 1000 for all cells (pilot showed W = 1000 vs 3000 made little difference),
   to keep the 36-cell run within the time budget.
5. (16:22) To fit the time budget, the 17 non-primary cells per chain run DtACI with seed 0 only and skip the
   linear quantile regression baseline (used only in the main table and the pluggability study). The primary
   cell keeps all methods and 5 DtACI seeds. Base cells already finished before this change contain the extra
   entries; they are not used.
