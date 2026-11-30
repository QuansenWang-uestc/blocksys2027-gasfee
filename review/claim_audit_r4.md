# Claim audit (version 4)

Scope: every statement added or changed in this version, plus every universal word in the abstract, introduction,
contributions, conclusion, captions and limitations. Each number is a `numbers.tex` key; `review/recompute_r3.tsv`
recomputes every key used in the paper and the supplement with separate code (0 failures; the only keys not recomputed
are the date string `phJ4_adj_day` and the illustrative constant `bound_N_wallet` = 1,000).

| Statement (location) | Support | Holds? | Action |
|---|---|---|---|
| Calibrators keep the long-run miss rate, measured by the feedback rule, at most alpha plus a vanishing term, under a bounded-threshold assumption (abstract, intro, contributions) | Prop. 1; full proof in supplement S2 | yes (proof) | kept; "for any fee sequence" removed everywhere |
| Bound concerns proxy misses; uninformative for a single low-volume wallet: 48 points at 1,000 transactions per horizon, below 1 point only from 48,000 (Sect. 4.3) | `bound_pp_wallet`, `bound_N_1pp` = 2*Theta/(eta*N_h) | yes | kept |
| Assumption (i) failed in 3 of 2.48M H1 blocks, none in H2 | `clip_H1_n`, `clip_H2_n` | yes | kept |
| J1: 1.32% vs immediate, 0.68% [0.58, 0.81] vs threshold, miss 10.0%; 3-block and alpha 0.05 confirm; short check on latest days agrees (abstract) | J1-J5 keys, Table 2, Table S1 | yes (all five pre-specified runs pass) | H2 demoted to a clause |
| Post hoc: alpha 0.01 Ebb saves 1.69% vs immediate; threshold and dip become more expensive than immediate | `phH1a01_*` | yes | kept |
| Ebb at alpha 0.01 is 3.00% [2.85, 3.15] cheaper than the median-tip wallet (abstract, intro, conclusion) | `phWH1_p50_svs/slo/shi` | yes | kept |
| Base fee is 98.1% of what the median-tip wallet pays (intro) | `phWH1_p50_baseshare` | yes | replaces the 99.7% claim that relied on the calibrated tip |
| Ebb (alpha 0.1) 2.82% [2.67, 2.99] cheaper than medium wallet on H1, cheaper on every day; low setting 1.93% | `phWH1_p50_vs/lo/hi/daywin`, `phWH1_p25_vs` | yes (day win 100%) | kept |
| Calibrated tip contributes 1.52%, timing a further 1.32% | `phWH1_p50_immvs`, `J1_lsm_sav`; (1-0.0152)(1-0.0132) = 1-0.0282 | yes | kept |
| Wallet misses at most 0.011% (Table 3 caption); medium wallet 0.006% on H1 | `phW_maxmiss`, `phWH1_p50_miss` | yes | kept |
| Ebb beats each further baseline in all four windows, all H1 intervals above zero (Table 3) | `ph*_ext_*` | yes (smallest H1 lower bound 0.39) | kept |
| 37.9% vs 17.8% of proxy inclusions at the margin; 76.5% of Ebb's inclusions broadcast with 2-9 blocks left, 43.7% of those at the margin; gas-used ratio before broadcast 0.38 vs 0.50; full-horizon margin share 30.6% | `phJ1_*_margin`, `phMDH1_*` | yes | kept; "explain" limited to these two measured effects |
| Ebb misses up to about one point more than immediate after correction at alpha 0.1 | 10.8-11.9 vs 10.3-10.9 (gaps 0.5 / 1.0) | yes | kept |
| Matched comparison: Ebb at alpha 0.05 misses 5.6-6.4% (corrected) < immediate at 0.1 (10.3-10.9%), 1.45% cheaper | `phM_*` | yes | kept |
| At alpha 0.01 the corrected gap shrinks to a few tenths; threshold misses more than Ebb | 1.2-1.6 vs 1.0-1.1; threshold 1.5-2.3 | yes | kept |
| With a 2x miss charge Ebb saves 2.36% (alpha 0.01) to 0.49% (alpha 0.1) over threshold on H1 | `phH1a01/phH1a02/phJ3/phJ1_lsm_pen1_vs_thr` = 2.36, 1.03, 0.69, 0.49 | yes (monotone, endpoints) | kept |
| H2, alpha 0.01: miss 0.87% (imm 0.39%), saves 3.42%, and 2.73% with the 2x charge | `phH2a01_*` | yes | kept |
| Ebb saves 0.80 gwei/gas vs medium wallet, 2.2x the timing saving of 0.37; 0.85 at alpha 0.01 (Discussion) | `phWH1_p50_gwei*`, `phJ1_gwei` | yes | kept |
| H2 relative saving larger "consistent with" update-rule-driven oscillation; ten days too few to establish | J4 vs J1 | scoped | softened |
| 30-day bins: Ebb 1.02-1.69% vs immediate per bin | `J1_bins_*` (bin_stats.json saving_pct vs immediate) | yes | ambiguity fixed |
| Related work: Crapis et al. (blobs vs calldata, blob sharing), Huang et al. (blob market, cost-minimising batching), Zhang & Zhang (waiting time), Bastani et al. (multivalid conformal) | arXiv/NeurIPS abstracts; verify_bib OK | yes | added |
| Immediate baseline described as "same calibrated tip; real wallets pay higher tips" | Sect. 5 | yes | replaces "what wallets do today" |

## Round-4 review fixes (2026-11-30 03:00 CST)
| Claim (new/changed text) | Source | Check |
|---|---|---|
| Ebb 1.12% [1.01,1.26] cheaper than limit order, 1.17% [1.11,1.23] than RBF on H1; 1.18%/1.45% at alpha=0.01 | results/r3/posthoc/bump/eval_H1*.json | recompute_bump.py: plain-Python re-implementation on 3,000 decisions per run + re-aggregation, 36 checks 0 fail |
| "at similar miss rates" | limit 9.3%, RBF 10.0%, Ebb 10.0% (alpha=0.01: 1.0/1.0/1.0) | ok ("similar", not "equal": limit is 0.7 pt lower) |
| limit order strongest on dev window A (0.22%), 0.80% on B | eval_dA/dB.json vs phdA/phdB_ext_* | on B forecast-then-stop (0.35) and linear LSM (0.44) are closer, so the text says window A only |
| limit order saves only 0.21% vs immediate on H1 | eval_H1.json sav_vs_imm_pct | ok |
| selection rule / parameters (rho, kappa, m) | bump/selected.json, re-derived from grid_d*.json | ok |
| RBF rarely needs its replacement on dev and H2 | phase2 share 0.4%/0.3%/0% (dA/dB/H2); 36% on H1 | text restricted to dev and H2 |
| H2: immediate misses 0.4% vs Ebb 4.6%, so part of the saving is bought with miss budget | J4 summary | old "oscillation driven by update rule" interpretation removed |
| calibrators start at theta_h = 0, separate per policy | sim.simulate theta0=0.0, one call per policy | ok |
| Prop. 1 covers the virtual per-block decision stream only | method text | statement, no number |
| Bai et al. description | arXiv:2512.21923 abstract (within-interval timing, mempool observable, fee bumping, modelled users) | ok |
| Blocknative: quantile base-fee predictions a few blocks ahead, max fee from them | Blocknative docs (search result: up to 5 blocks, 50%/99% confidence) | docs host unreachable by curl/WebFetch from this machine; content confirmed via search snippets |
| Proxy-margin "two effects" moved to supplement Sect. S5 | margin_detail_H1.json | unchanged numbers |
