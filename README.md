# Release: Ebb, deadline-guaranteed transaction timing on Ethereum

## Authors

- Quansen Wang (corresponding author) · 2024190906015@std.uestc.edu.cn · [ORCID 0009-0001-3123-0605](https://orcid.org/0009-0001-3123-0605)
- Danyang Feng · 2024190906023@std.uestc.edu.cn · [ORCID 0009-0003-2039-2961](https://orcid.org/0009-0003-2039-2961)
- Pinjia Lu · 2024190906033@std.uestc.edu.cn · [ORCID 0009-0008-8214-5655](https://orcid.org/0009-0008-8214-5655)

Glasgow College, University of Electronic Science and Technology of China, Chengdu, China

[Public repository](https://github.com/QuansenWang-uestc/blocksys2027-gasfee)

## AI use

The authors used Claude (Anthropic) to assist with writing code, plotting figures, and polishing the manuscript. All other work was completed by the human authors, who reviewed and verified all content and take full responsibility for it.

## LaTeX sources

Compile [`manuscript/main.tex`](manuscript/main.tex) with pdfLaTeX from the `manuscript/` directory. Run BibTeX and rerun pdfLaTeX when building locally.

Compile [`supplementary/supplement.tex`](supplementary/supplement.tex) with pdfLaTeX from the `supplementary/` directory. Run BibTeX there if the supplement has a bibliography.

## Release contents

This release contains the code, the pre-specified protocol and the result summaries behind the paper
"Ebb: Riding Ethereum's Base-Fee Oscillation to Cut Transaction Costs under a Deadline Guarantee" (BlockSys 2027 submission).
- Every number in the paper is a key in `manuscript/numbers.tex`.
- `code/r3/write_numbers_r3.py` writes that file from the result files and adds one provenance comment per key.
- `code/r3/recompute_r3.py` recomputes every key used in the paper with separate code (`review/recompute_r3.tsv`: one row per check, 0 failures). The shipped `numbers.tex` holds the keys used in the paper and its supplement.

## Pre-specification
- `experiments/preregistration_r3.md` is the pre-specified protocol: frozen design, code hashes, held-out block ranges, five runs J1–J5, decision rule, and an appended results log.
- `logs/prereg_hash.txt` records its sha256 at 2026-11-29 14:16:41 CST, before the held-out data were read: `f6c63d326df95d4aae4e47f2bc377865075de6262ed3d369ac8f0857be108817`.
  The hash covers the content above the line `## Log (appended)`, with trailing blank lines removed and a single final newline.
- `code/r3/CODE_SHA256SUMS` holds the hashes of the four frozen files (`sim.py`, `policies.py`, `run_eval.py`, `stats_r3.py`). `run_confirm.sh` checks them before it runs.
- In the released copy of the appended log of `preregistration_r3.md`, the internal host name of the remote CPU server was replaced by "remote server". The hashed part of the protocol contains no host name and is unchanged; check it with `head -n $(grep -n '^## Log (appended)' experiments/preregistration_r3.md | cut -d: -f1) experiments/preregistration_r3.md | head -n -1 | sed -e :a -e '/^\n*$/{$d;N;ba' -e '}' | sha256sum`.

## Contents

| Path | What it is |
|---|---|
| `code/r3/sim.py` | Online evaluator (numba): inclusion proxy, tip rule, per-horizon delayed quantile tracking, miss accounting |
| `code/r3/policies.py` | Features, immediate, dip rule, EMA threshold rule, Ebb (least-squares Monte Carlo with gradient boosting), oracle |
| `code/r3/run_eval.py` | One run: rolling refit over a block range, writes per-decision `.npz` files and `summary.json` |
| `code/r3/stats_r3.py` | Paired day-block bootstrap with Holm correction (`stats_lsm.json`) |
| `code/r3/run_confirm.sh` | Runs J1–J5 once (refuses to run twice) |
| `code/r3/horizon_miss.py`, `step_stats.py`, `bin_stats.py`, `clip_check.py`, `dev_oscillation.py` | Descriptive analyses used in the paper |
| `code/r3/validate_proxy.py` | Proxy validation against the Flashbots Mempool Dumpster (CC-0) |
| `code/fetch_holdout.py`, `code/r3/build_holdout.py`, `assemble_holdout.py`, `make_wei.py`, `check_chunks.py` | Data download and array building |
| `code/r3/pilot_*.py` | Development-only pilots |
| `results/r3/**/summary.json`, `stats_lsm.json`, `horizon_miss.json`, `step_stats.json`, `bin_stats.json` | Results of every run (development, ablations, J1–J5) |
| `results/r3/*.json` | Oscillation statistics, proxy validation, held-out build record (hashes of the held-out arrays), clip check |
| `code/r3/policies_ext.py`, `run_eval_ext.py` | POST HOC: five further stopping rules (step-dependent threshold, gas-used rule, gas-used + EMA, linear LSM, forecast-then-stop) |
| `code/r3/posthoc_stats.py`, `posthoc_ops.py`, `posthoc_payoff.py`, `proxy_margin.py`, `proxy_adjusted.py`, `fetch_ethusd.py` | POST HOC: bootstrap against the extra baselines; miss penalties, short-run and per-horizon misses; absolute savings (ETH/USDT daily closes, `data/eth_usd_daily.json`); proxy accuracy at its margin and margin-adjusted miss rates |
| `code/r3/posthoc_wallet.py`, `posthoc_matched.py`, `posthoc_margin_detail.py` | POST HOC: immediate broadcast with fee-history wallet tips; Ebb at alpha 0.05 against immediate broadcast at alpha 0.1; margin share by remaining horizon |
| `code/r3/remote_posthoc.sh`, `remote_posthoc_stats.sh` | POST HOC: the commands of the post-hoc runs (written to `results/ph_*`; the paper reads them from `results/r3/posthoc/ph_*`) |
| `results/r3/posthoc/**` | POST-HOC results: other alpha, extra baselines, wallet tips, proxy margin |
| `manuscript/`, `figures_src/` | LaTeX sources, `numbers.tex`, figure scripts |
| `review/` | Independent recomputation output and claim audit |

The release does not contain the raw RPC responses, the fee arrays (`data/r3_*.npz`, about 1.6 GB) or the per-decision files (`results/r3/**/*.npz`, about 680 MB). The scripts below regenerate all of them.

## Post-hoc analyses
Everything under `results/r3/posthoc/`, every `posthoc_ops.json` and `proxy_adjusted.json` in `results/r3/confirm/`, and every key of `numbers.tex` whose name starts with `ph` was computed after the confirmatory runs. These analyses are labelled post hoc in the paper and its supplement and do not change J1–J5.

## Rebuild

Requirements:
- Python 3.12 with numpy, pandas, scikit-learn, numba 0.60, matplotlib and requests;
- pdflatex, bibtex and TikZ.

```bash
# 1. data: eth_feeHistory from public RPC endpoints (generic User-Agent, cached responses)
python3 code/fetch_feehistory.py eth 18800000 26446000 --threads 4                  # development range
python3 code/build_dataset.py eth 18800000 26446000
python3 code/r3/make_wei.py data/eth_fees.npz data/r3_eth_w.npz
python3 code/fetch_holdout.py eth 15537394 18799999 ; python3 code/fetch_holdout.py eth 26445184 26518000
python3 code/r3/build_holdout.py 15537394 18799999 data/r3_holdout_merge_w.npz
python3 code/r3/build_holdout.py 26445184 26518000 data/r3_tail_only_w.npz
python3 code/r3/assemble_holdout.py
# 2. development runs (example: window A, K = 10) and the confirmatory runs
python3 code/r3/run_eval.py data/r3_eth_w.npz 19600000 20600000 10 0.1 results/r3/dev2_A --pct 5 --stride 5
python3 code/r3/stats_r3.py results/r3/dev2_A/K10_a0.1_p5 lsm immediate,dip,threshold 0
bash code/r3/run_confirm.sh . && mkdir -p results/r3 && cp -r results/confirm results/r3/confirm   # runs once only
# 3. (post hoc) other alpha, extra baselines and their statistics: see code/r3/remote_posthoc.sh and remote_posthoc_stats.sh,
#    then move results/ph_* to results/r3/posthoc/; python3 code/r3/posthoc_payoff.py; proxy_margin.py / proxy_adjusted.py;
#    posthoc_wallet.py, posthoc_matched.py and posthoc_margin_detail.py (usage in each file's docstring)
# 4. numbers.tex, figures, paper and supplement, independent recomputation
bash build_release.sh
```

If you skip steps 1–3, `build_release.sh` rebuilds the figures that need no arrays and the PDF from the shipped `numbers.tex`.

The scripts read the interpreter from `$PY` (default `python3`). The interpreter and folder paths of the original machines were replaced by these defaults; nothing else in the code was changed.
