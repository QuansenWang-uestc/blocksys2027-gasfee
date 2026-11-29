# Pilot log (Ethereum dev split only; test split untouched)

Dev = blocks [19,100,000, 19,425,663] (the dataset built at 15:40 ended 923 blocks before the Dencun block;
the final runs rebuild the full dev split). Primary cell p=25, k=3, 1-alpha=0.90. Base predictor for all online
wrappers: GBM quantile model fitted on train (sklearn HistGradientBoostingRegressor, loss=quantile,
max_iter=300, default early stopping, random_state=0), on scale-free features and the target
log(Y+eps) - ref_t (ref_t = 20-block rolling median of log(R^(p)+eps)).

## v0 (logs/pilot_v0_p25k3.log, results/pilot/pilot_dev_p25_k3_a0.1.json)
- Raw baselines miss the target: geth-style 0.363 coverage, EMA 0.804, last-block 0.848, constant 0.994 (tip 0.1 gwei).
- All online wrappers reach 0.896-0.901 overall. Plain ACI/QT under-cover the full-block regime (0.877-0.885).
- Problem found: ACI with gamma >= 0.005 drives alpha_t <= 0 often; the "infinite" set was coded as a
  log-offset of +12 (x160k), giving absurd mean tips. Fix (v1): cap the infinite set at the largest score in the
  window (a finite, data-driven maximum tip). Applied to ACI, DtACI and grouped ACI alike.
- RC3-QT (per-regime quantile tracking, 3 base-fee-direction regimes) removes the regime gap (max 0.1 pp vs 2.2 pp
  for QT) at the same mean tip.

## Diagnostic (logs/pilot_groups.log)
- Conditional coverage of plain QT across candidate observable partitions on dev: the largest gap is the tip-spike
  indicator (current R^(p) above its 20-block median): 0.845 vs 0.918 (p25,k3). Full blocks: 0.880.
  For p=50,k=1 no partition shows a gap > 1 pp.

## v1 (revision 1; logs/pilot_v1_p25k3.log, results/pilot/pilot_v1_dev_p25_k3_a0.1.json)
- Proposed partition = base-fee direction (3) x tip spike (2) = 6 groups (RC6).
- RC6-QT (eta 0.005/0.01): overall 0.9007, max regime gap 0.10/0.11 pp, spike-group coverage 0.901/0.899 and
  0.901/0.900 (QT: 0.919/0.843), mean tip 0.0467/0.0468 gwei vs QT 0.0444/0.0446 (+5.2%/+4.9%),
  log-pinball 0.1864 (best of all methods; QT 0.1878, ACI 0.1881, DtACI 0.197).
- ACI with the cap still yields very large mean tips for gamma >= 0.01 (max-score cap is expensive in heavy tails).

## Decision (15:50)
- Go. Proposed method = RC6-QT (delay-aware, per-group quantile tracking on log-ratio scores).
  RC3-QT and RC6-ACI are kept as ablations (partition and engine).
- Go rule check (prereg): max per-regime gap 0.10 pp <= 2 pp and < ACI (2.33) and QT (2.19): yes; overall gap
  0.07 pp <= 1 pp: yes; mean tip within +5% of the cheaper of ACI/QT: +4.9% (eta 0.01) / +5.2% (eta 0.005), i.e.
  borderline. This cost increase is reported in the paper.
- Hyperparameter selection rule for all methods and all cells (fixed now, applied automatically by code):
  choose the grid value with the lowest dev log-pinball loss. Grids: ACI gamma {0.002,0.005,0.01,0.02} x W {1000,3000};
  QT / RC3-QT / RC6-QT eta {0.005,0.01,0.02,0.05}; RC6-ACI as ACI; rolling quantile W {300,1000,3000,10000};
  DtACI W {1000,3000} (gamma grid and sigma, eta from the paper); EMA half-life 10 blocks (fixed heuristic).
- Online methods start 20,000 blocks before dev (inside train) and run continuously through test.
