#!/usr/bin/env bash
# Rebuild the paper from this release.   PY=python3 bash build_release.sh
# If the per-decision files of the confirmatory runs exist (results/r3/confirm/**/*.npz, written by run_confirm.sh),
# numbers.tex is regenerated and checked by the independent recomputation. Otherwise the shipped numbers.tex is used.
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
if [ -f results/r3/confirm/H1/K10_a0.1_p5/lsm.npz ] && [ -f data/r3_holdout_merge_w.npz ]; then
  $PY code/r3/clip_check.py > /dev/null
  $PY code/r3/write_numbers_r3.py
  REGEN=1
else
  echo "per-decision files not found: using the shipped manuscript/numbers.tex and figure PDFs"
fi
if [ -n "$REGEN" ]; then $PY figures_src/make_figures_r3.py; fi
(cd figures_src && pdflatex -interaction=nonstopmode -halt-on-error fig_overview.tex > /dev/null) && cp figures_src/fig_overview.pdf manuscript/
(cd manuscript && pdflatex -interaction=nonstopmode -halt-on-error main > /dev/null && bibtex main > /dev/null \
   && pdflatex -interaction=nonstopmode -halt-on-error main > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error main > /dev/null)
(cd manuscript && pdflatex -interaction=nonstopmode -halt-on-error supplement > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error supplement > /dev/null)
echo "paper: manuscript/main.pdf ($(pdfinfo manuscript/main.pdf 2>/dev/null | awk '/Pages/{print $2}') pages)"
if [ -n "$REGEN" ]; then $PY code/r3/recompute_r3.py | head -3; fi
