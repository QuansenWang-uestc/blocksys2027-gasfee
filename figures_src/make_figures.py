"""Data figures; every plotted value is read from manuscript/numbers.tex (written by code/write_numbers.py).
Style: _shared/figstyle.py palette (Okabe-Ito; proposed method #D55E00), sans-serif, LNCS text width 12.2 cm.
Little text: axis labels, legends and short panel titles only (PAPER_PROMPT section 7)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import numpy as np                       # import numpy/matplotlib BEFORE adding _shared (its numbers.py shadows stdlib)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.append(str(ROOT / "tools"))
import numbers_io as nio
import figstyle as fs

fs.set_style(8)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
                     "mathtext.fontset": "dejavusans", "legend.handlelength": 1.6})
N = nio.load(ROOT / "manuscript" / "numbers.tex")
W = 4.8   # LNCS text width in inches (12.2 cm); figures are included at this width (no scaling)
OUT = ROOT / "manuscript"


def L(key):
    v = nio.as_list(N.get(key))
    if v is None:
        raise SystemExit(f"missing figure key {key}; run code/write_numbers.py first")
    return np.array(v, dtype=float)


COL = {"geth": fs.BASE[5], "const": fs.BASE[2], "gbmraw": fs.BASE[1], "splitconf": fs.BASE[3], "aci": fs.BASE[4],
       "qt": fs.BASE[0], "rc6qt": fs.OURS}
MK = {"geth": "v", "const": "s", "gbmraw": "^", "splitconf": "D", "aci": "P", "qt": "o", "rc6qt": "o"}
LAB = {"geth": "Geth oracle", "const": "Constant tip", "gbmraw": "GBM (static)", "splitconf": "Split conformal",
       "aci": "ACI", "qt": "QT", "rc6qt": "RCQT (ours)"}

# ---------------- Fig. 2: Ethereum test period, monthly label level and inclusion rate
months = L("fig_months").astype(int)
first = N["fig_month_first"]
y0, m0 = int(first[:4]), int(first[5:7])
lab = [f"{y0 + (m0 - 1 + i) // 12}-{(m0 - 1 + i) % 12 + 1:02d}" for i in range(len(months))]
tick = [i for i, s_ in enumerate(lab) if s_.endswith(("-01", "-07"))]
fig, axs = plt.subplots(2, 1, figsize=(W, 2.65), sharex=True, gridspec_kw={"height_ratios": [1, 1.9]})
ax = axs[0]
ax.plot(months, L("fig_month_q90Y"), color=fs.INK, lw=1.1, marker="o", ms=2.2)
ax.set_yscale("log"); ax.set_ylabel("Label q90 (gwei)")
ax = axs[1]
for nm in ["geth", "const", "splitconf", "gbmraw", "qt", "rc6qt"]:
    v = L(f"fig_month_{nm}")
    ours = nm == "rc6qt"
    ax.plot(months, v, color=COL[nm], lw=1.5 if ours else 0.9, label=LAB[nm], zorder=6 if ours else 3,
            marker=MK[nm], ms=2.6 if ours else 2.2, mfc=COL[nm] if ours else "white", mew=0.7)
ax.axhline(90, color=fs.INK, ls=":", lw=0.8, zorder=2)
ax.set_xticks(tick); ax.set_xticklabels([lab[i] for i in tick])
ax.set_ylabel("Inclusion rate (%)"); ax.set_ylim(0, 103); ax.set_xlim(-0.5, len(months) - 0.5)
fig.legend(*ax.get_legend_handles_labels(), ncol=6, loc="lower center", fontsize=6.6, bbox_to_anchor=(0.53, -0.07),
           columnspacing=0.9, handletextpad=0.4, handlelength=1.4)
for a_ in axs:
    for ym in ["2025-05", "2025-12"]:
        if ym in lab:
            a_.axvline(lab.index(ym), color=fs.GREY, lw=0.6, ls=(0, (1, 2)), zorder=1)
for nm_, ym in [("Pectra", "2025-05"), ("Fusaka", "2025-12")]:
    if ym in lab:
        axs[0].text(lab.index(ym) + 0.25, axs[0].get_ylim()[1], nm_, fontsize=7, va="top", color="#555555")
fs.save(fig, OUT / "fig_monthly.pdf")

# ---------------- Fig. 3: (a,b) inclusion rate per market state, main setting; (c,d) worst-state shortfall, 18 settings
STATES = ["fall", "fall\nspike", "rise", "rise\nspike", "full", "full\nspike"]
MKS = {"qt": "o", "aci": "P", "rc6qt": "D"}
GRID = [(p, k, a) for p in [25, 50] for k in [1, 3, 10] for a in [0.2, 0.1, 0.05]]
order = sorted(range(18), key=lambda i: (GRID[i][1], GRID[i][0], -GRID[i][2]))   # group by k
xpos = np.array([j + 0.8 * [1, 3, 10].index(GRID[i][1]) for j, i in enumerate(order)])
fig, axs = plt.subplots(2, 2, figsize=(W, 3.45), gridspec_kw={"height_ratios": [1.1, 1], "hspace": 0.62, "wspace": 0.12})
for col, (pre, title) in enumerate([("e", "Ethereum"), ("b", "Base")]):
    ax = axs[0, col]
    x = np.arange(6)
    ax.axhline(90, color=fs.INK, ls=":", lw=0.8, zorder=1)
    for j, nm in enumerate(["qt", "aci", "rc6qt"]):
        v = L(f"fig_{pre}_states_{nm}")
        ax.vlines(x + (j - 1) * 0.22, 90, v, color=COL[nm], lw=0.8, alpha=0.6, zorder=2)
        ax.scatter(x + (j - 1) * 0.22, v, s=18 if nm == "rc6qt" else 14, marker=MKS[nm],
                   color=COL[nm], label=LAB[nm], zorder=4 if nm == "rc6qt" else 3, lw=0)
    ax.set_xticks(x); ax.set_xticklabels(STATES, fontsize=7)
    ax.set_ylim(85.8, 98.8); ax.set_yticks([86, 90, 94, 98]); ax.set_title(f"{title}: per state", fontsize=8)
    ax.grid(axis="x", visible=False); ax.set_xlim(-0.5, 5.5)
    ax = axs[1, col]
    q = L(f"fig_{pre}_grid_short_qt")[order]; r = L(f"fig_{pre}_grid_short_rc6qt")[order]
    ax.vlines(xpos, np.minimum(q, r), np.maximum(q, r), color=fs.LIGHT, lw=1.6, zorder=1)
    ax.scatter(xpos, q, s=14, color=COL["qt"], marker=MKS["qt"], zorder=3, lw=0)
    ax.scatter(xpos, r, s=16, color=fs.OURS, marker=MKS["rc6qt"], zorder=4, lw=0)
    centers = [xpos[6 * g: 6 * g + 6].mean() for g in range(3)]
    ax.set_xticks(centers); ax.set_xticklabels(["$k$=1", "$k$=3", "$k$=10"])
    ax.set_title(f"{title}: 18 settings", fontsize=8); ax.grid(axis="x", visible=False)
    ax.set_xlim(xpos.min() - 0.8, xpos.max() + 0.8)
    ax.set_ylim(-0.4, max(L("fig_b_grid_short_qt").max(), L("fig_e_grid_short_qt").max()) * 1.08)
    if col == 1:
        axs[0, 1].set_yticklabels([]); axs[1, 1].set_yticklabels([])
axs[0, 0].set_ylabel("Inclusion rate (%)")
axs[1, 0].set_ylabel("Worst shortfall (pp)")
fig.legend(*axs[0, 0].get_legend_handles_labels(), ncol=3, loc="upper center", fontsize=7, bbox_to_anchor=(0.53, 1.03))
fs.save(fig, OUT / "fig_states.pdf")
print("figures written")
