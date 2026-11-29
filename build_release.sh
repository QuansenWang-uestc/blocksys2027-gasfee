#!/usr/bin/env bash
# Rebuild the paper from this release.
#   PY=python3 bash build_release.sh
# If the per-decision arrays of the main setting exist (results/<chain>/arrays_p25_k3_a0.1.npz, written by
# code/run_all.py) and data/eth_fees.npz exists (code/build_dataset.py), numbers.tex is regenerated from the
# results and checked by the independent recomputation. Otherwise the shipped manuscript/numbers.tex is used:
# its monthly and case-window keys need the 360 MB arrays, which are not part of this release.
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
if [ -f results/eth/arrays_p25_k3_a0.1.npz ] && [ -f results/base/arrays_p25_k3_a0.1.npz ] && [ -f data/eth_fees.npz ]; then
  $PY code/write_numbers.py
  REGEN=1
else
  echo "arrays not found: using the shipped manuscript/numbers.tex"
fi
$PY figures_src/make_figures.py
(cd figures_src && pdflatex -interaction=nonstopmode -halt-on-error fig_overview.tex > /dev/null) && cp figures_src/fig_overview.pdf manuscript/
(cd manuscript && pdflatex -interaction=nonstopmode -halt-on-error main > /dev/null && bibtex main > /dev/null \
   && pdflatex -interaction=nonstopmode -halt-on-error main > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error main > /dev/null)
echo "paper: manuscript/main.pdf ($(pdfinfo manuscript/main.pdf 2>/dev/null | awk '/Pages/{print $2}') pages)"
if [ -n "$REGEN" ]; then $PY code/recompute_check.py | head -3; fi
