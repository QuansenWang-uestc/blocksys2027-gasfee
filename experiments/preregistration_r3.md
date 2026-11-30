# Pre-specification, round 3 (written 2026-11-29 14:20 CST, before any held-out value is read)

## 1. Question
A user must get an Ethereum transaction included within a deadline of K blocks with probability at least 1 - alpha
(long run). The base fee of block t+1 is known exactly after block t, and the base fee oscillates (dev data: lag-1
autocorrelation of log increments -0.25 to -0.27). Does a learned broadcast-time policy (LSM: Longstaff-Schwartz with
gradient-boosted continuation values, planning on base fee + planned tip) with per-horizon online deadline calibrators
lower the mean per-gas cost (base fee of the inclusion block + tip) compared with the strongest simple timing rule,
at the same deadline target?

## 2. Frozen design (all choices made on development data 18,800,000-26,445,183; see experiments/iterations.md It-0..It-8)
Code (sha256):
- code/r3/sim.py       20879ca937369939403cb875903556a98056ea712bedc7608f8c1fe3142a5abe
- code/r3/policies.py  d4a46ebfb73dc3c855a5b19e753bb627e15e371cfb8ff9d64e4fe3f1f3b585b2
- code/r3/run_eval.py  f8cf95626d6ddddda0d0b35c0c9ba409adc5f111e7f03463ccbd499d74f3d407
- code/r3/stats_r3.py  0207a7fcdaae235d23e8c94dddc1d02b1eef3d25252ea97c84714f7d316de467
- code/r3/build_holdout.py 22a016d8283aaee64a66ecea1f997b577bd1dbad9fbf37696dd98f18466fe761
Settings (run_eval.py defaults plus flags): competitive-inclusion threshold = 5th gas-weighted reward percentile of the block
(--pct 5); base tip predictor = 20-block rolling median of that percentile; horizon offsets delta_h = (1-alpha) train quantile;
per-horizon calibrators theta_h (delayed quantile tracking on the miss indicator), eta = 0.05, cap 12; missed decisions charged
base fee of block t+K+1 + tip; rolling refit every 250,000 blocks on the previous 750,000 matured blocks, stride 5;
LSM features "rich", HistGradientBoostingRegressor(max_iter=100, lr=0.1, max_leaf_nodes=31, min_samples_leaf=200, random_state=0);
threshold rule: EMA half-life in {2,4,8,16,32,64}, tau in [-0.15, 0.05] step 0.005, tuned on the same training window with the
same planning cost; dip rule: broadcast at the first step whose base fee is below the previous block's.
Policies: immediate, dip, threshold, lsm (proposed), oracle (hindsight reference, not a competitor).

## 3. Held-out data (never used before; chunks fetched 2026-11-29 13:23-15:00 into data/holdout_raw/eth/)
- H1: Ethereum blocks 15,537,394 (the Merge) .. 18,799,857 -> data/r3_holdout_merge_w.npz. Evaluation decisions: blocks
  16,320,000 .. 18,799,799 (the first 782,606 blocks only serve as training history). About 2.48M decisions, 344 days.
- H2: Ethereum blocks 26,445,184 .. 26,517,887 (after the end of all previous data), appended to the dev arrays
  -> data/r3_holdout_tail_w.npz. Evaluation decisions 26,445,184 .. 26,517,799 (about 72.6k decisions, 10 days); the first
  refit uses only dev blocks before 26,445,184.
Both sets are disjoint from every block used before (dev range 18,800,000-26,445,183).
build_holdout.py prints only counts and checksums. A MOCK_ dry run (fake arrays outside the project folder) tests the scripts
before the real run; MOCK files are deleted afterwards.

## 4. Runs (each exactly once, code/r3/run_confirm.sh, refuses to run twice)
- J1 (primary): H1, K=10, alpha=0.1
- J2: H1, K=3, alpha=0.1
- J3: H1, K=10, alpha=0.05
- J4: H2, K=10, alpha=0.1
- J5: H2, K=3, alpha=0.1
Statistics: stats_r3.py, paired day-block bootstrap (7200-block days, 2000 resamples, seed 0), lsm vs immediate, dip, threshold,
Holm across the three baselines within each run.

## 5. Hypotheses and decision rule
- P1 (primary, decides "method works"): in J1, the mean per-gas cost of lsm is lower than that of the threshold rule:
  saving > 0, 95% bootstrap CI lower bound > 0, Holm p < 0.05; and lsm deadline-miss rate <= alpha + 0.005.
- S1: in J1, lsm saving > 0 with CI lower bound > 0 vs immediate and vs dip.
- S2: lsm saving vs threshold > 0 (CI lower bound > 0) in each of J2, J3, J4, J5 (reported individually, pass/fail each).
- S3: every policy's deadline-miss rate <= alpha + 0.005 in every run (the calibrator works on held-out data).
- S4 (descriptive): fraction of the oracle's saving vs immediate captured by lsm and by threshold in J1.
All results are reported whether they pass or fail. If P1 fails, the round-3 method is reported as failing its
pre-specified test with exact numbers and the coordinator is informed; no further iteration on H1/H2.

## 6. Secondary (descriptive, after the confirmatory runs)
Proxy validation on the held-out-era Mempool Dumpster day 2023-11-15 (validate_proxy.py, p5 and p25, H1 arrays).

## Log (appended)
- 2026-11-29 14:17: the header time "14:20" is approximate; the file was hashed at 14:16:41 CST (logs/prereg_hash.txt). The hash line refers to the content above this log section.
- 2026-11-29 14:58: confirmatory runs J1-J5 finished once on the remote server (results/r3/confirm, logs/r3/remote/REAL_confirm_*.log).
  P1 PASS: J1 lsm vs threshold saving +0.68% [+0.58, +0.81], Holm p 0.0015 (bootstrap resolution), lsm miss 9.999%.
  S1 PASS: vs immediate +1.32% [+1.27, +1.38]; vs dip +1.40% [+1.22, +1.62].
  S2 PASS (all four): J2 +0.30% [+0.24, +0.39]; J3 +0.83% [+0.71, +0.99]; J4 +3.19% [+2.11, +4.06]; J5 +0.80% [+0.53, +1.02].
  S3 PASS: every policy's miss rate <= alpha in every run (max J1 0.1000, J3 0.0500, J5 0.0961).
  S4: lsm captures 1.32/3.41 = 39% of the oracle saving vs immediate in J1; threshold 0.64/3.41 = 19%.
  Note: H2 spans 72,616 decisions (10.1 days); the bootstrap uses 11 groups of 7,200 blocks (the last one partial).
- 2026-11-29 15:40 (correction): the J1-J5 runs finished at 14:40 CST (CONFIRM.DONE, the remote run log), not 14:58 as written above. To check the hash, take the content above the line "## Log (appended)", strip trailing blank lines and end it with one newline; its sha256 is f6c63d326df95d4aae4e47f2bc377865075de6262ed3d369ac8f0857be108817 (verified 15:40).
