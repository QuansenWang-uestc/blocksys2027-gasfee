"""Round 3 data figures (read result files only); redrawn 2026-11-30 following the K-Dense
scientific-visualization skill (object-oriented Matplotlib, constrained layout, final printed size,
colour + marker redundancy, legends outside the data, vector PDF with embedded TrueType fonts).
fig_osc.pdf     (a) autocorrelation of log base-fee changes by lag, (b) hindsight base-fee saving vs deadline K; dev, H1, H2.
fig_time.pdf    (a) saving vs immediate over H1 (30-day block bins) for Ebb, threshold rule and oracle (J1),
                (b) distribution of the broadcast step for Ebb and the threshold rule (J1).
Data, estimators and axis semantics are unchanged from the previous version; only the drawing changed."""
import sys, json, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "r3"; MAN = ROOT / "manuscript"


# ---------------------------------------------------------------- fonts: one sans family for all figures
def _otf_to_ttf(src, dst):
    """Nimbus Sans (the Helvetica clone that LaTeX's helvet package uses in fig_overview) ships as CFF .otf;
    convert it to TrueType so the PDF embeds plain CID TrueType fonts (pdf.fonttype 42)."""
    from fontTools.ttLib import TTFont, newTable
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    f = TTFont(src); gs = f.getGlyphSet(); order = f.getGlyphOrder(); glyphs = {}
    for name in order:
        pen = TTGlyphPen(gs); gs[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True)); glyphs[name] = pen.glyph()
    f["loca"] = newTable("loca"); f["glyf"] = g = newTable("glyf"); g.glyphOrder = order; g.glyphs = glyphs
    del f["CFF "]
    m = newTable("maxp"); m.tableVersion = 0x00010000
    for k in ["maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
              "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"]:
        setattr(m, k, 1 if k == "maxZones" else 0)
    f["maxp"] = m; f["head"].indexToLocFormat = 0; f["head"].glyphDataFormat = 0
    f["post"].formatType = 2.0; f["post"].extraNames = []; f["post"].mapping = {}; f["post"].glyphOrder = order
    f.sfntVersion = "\x00\x01\x00\x00"; f.save(dst)


def _sans_family():
    want = {"NimbusSans-Regular", "NimbusSans-Italic", "NimbusSans-Bold"}
    otf = {Path(e.fname).stem: e.fname for e in fm.fontManager.ttflist
           if e.name == "Nimbus Sans" and Path(e.fname).stem in want and e.fname.endswith(".otf")}
    try:
        if set(otf) == want:
            tmp = Path(tempfile.mkdtemp(prefix="nimbus_ttf_"))
            fm.fontManager.ttflist = [e for e in fm.fontManager.ttflist if e.name != "Nimbus Sans"]
            for st, src in otf.items():
                dst = tmp / (Path(src).stem + ".ttf"); _otf_to_ttf(src, dst); fm.fontManager.addfont(str(dst))
            return "Nimbus Sans"
    except Exception as exc:  # fall back to a metric-compatible sans if the conversion is unavailable
        print("font conversion skipped:", exc)
    return None


SANS = _sans_family()
fs.set_style(8)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ([SANS] if SANS else []) + ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": SANS or "Liberation Sans", "mathtext.it": (SANS or "Liberation Sans") + ":italic",
    "mathtext.fallback": "stixsans",
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "savefig.bbox": None,              # keep the exact figure size (final printed size)
    "savefig.facecolor": "white", "figure.facecolor": "white",
    "pdf.fonttype": 42,
})
W = 4.8  # LNCS text width in inches (12.2 cm); figures are drawn at their final printed size
LBL = {"lsm": "Ebb", "threshold": "Threshold rule", "oracle": "Oracle"}
COL = {"lsm": fs.OURS, "threshold": fs.BASE[0], "oracle": "#7A7A7A"}
MK = {"lsm": "s", "threshold": "o"}


def panel(ax, s):
    ax.set_title(s, loc="left", fontweight="bold", pad=3)


def lollipop(ax, x, y, color, marker, ms=3.0):
    ax.vlines(x, 0, y, color=color, lw=1.0)
    ax.plot(x, y, ls="none", marker=marker, ms=ms, color=color, mec=color, clip_on=False)


def save(fig, name):
    fig.savefig(MAN / name, metadata={"CreationDate": None}); plt.close(fig)


# ---------------------------------------------------------------- fig_osc
dev = json.loads((RES / "dev_oscillation.json").read_text())
h1p = RES / "H1_oscillation.json"
h1 = json.loads(h1p.read_text()) if h1p.exists() else None
h2p = RES / "posthoc" / "H2_oscillation.json"          # POST-HOC descriptive statistic of H2
h2 = json.loads(h2p.read_text()) if h2p.exists() else None
# datasets take neutral/base hues; vermillion stays reserved for the proposed method (Ebb)
sets = [("Dev.", dev, "#6E6E6E", "o")] + ([("H1", h1, fs.BASE[0], "s")] if h1 else []) \
     + ([("H2", h2, fs.BASE[1], "^")] if h2 else [])
fig, ax = plt.subplots(1, 2, figsize=(W, 1.75), layout="constrained")
fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02, wspace=0.06)
lags = np.arange(1, 13)
wd = 0.90 / len(sets)
for i, (nm, d, c, mk) in enumerate(sets):
    lollipop(ax[0], lags + (i - (len(sets) - 1) / 2) * wd, np.array([d["acf"][str(l)] for l in lags]), c, mk)
ax[0].axhline(0, color=fs.INK, lw=0.6, zorder=1)
ax[0].set_xlabel("lag (blocks)"); ax[0].set_ylabel("autocorrelation"); ax[0].set_xticks([1, 4, 8, 12])
ax[0].set_xlim(0.4, 12.6)
panel(ax[0], "(a)")
Ks = np.arange(1, 31)
for nm, d, c, mk in sets:
    ax[1].plot(Ks, [d["oracle_base_saving_pct"][str(k)] for k in Ks], color=c, lw=1.2, marker=mk, ms=3.2,
               markevery=(4, 5), label=nm)
# realised oracle saving (with tips, deadline target and miss charges) of the held-out runs, K = 3 and 10
orc = []
for sub, K_ in [("confirm/H1/K3_a0.1_p5", 3), ("confirm/H1/K10_a0.1_p5", 10)]:
    sp = RES / sub / "summary.json"
    if sp.exists():
        orc.append((K_, json.loads(sp.read_text())["policies"]["oracle"]["saving_vs_immediate_pct"]))
if orc:
    ax[1].plot([k for k, _ in orc], [v for _, v in orc], ls="none", marker="*", ms=7, color=fs.INK,
               label="H1 oracle, net")
ax[1].set_xlabel("deadline $K$ (blocks)"); ax[1].set_ylabel("hindsight saving (%)")
ax[1].set_xlim(0, 31); ax[1].set_ylim(-0.6, 16.4)
panel(ax[1], "(b)")
handles = [Line2D([], [], color=c, marker=mk, ms=3.2, lw=1.2, label=nm) for nm, _, c, mk in sets]
if orc:
    handles.append(Line2D([], [], ls="none", marker="*", ms=7, color=fs.INK, label="H1 oracle, net"))
fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False,
           handlelength=1.8, columnspacing=1.4, borderaxespad=0.0)
save(fig, "fig_osc.pdf")

# ---------------------------------------------------------------- fig_time (J1)
J1 = RES / "confirm" / "H1" / "K10_a0.1_p5"
if (J1 / "lsm.npz").exists():
    Z = {p: np.load(J1 / f"{p}.npz") for p in ["immediate", "threshold", "lsm", "oracle"]}
    blk = Z["immediate"]["block"]; bins = (blk - blk[0]) // 216_000
    nb = int(bins.max()) + 1
    keep = np.bincount(bins) >= 100_000
    cost = {p: np.bincount(bins, weights=Z[p]["base"] + Z[p]["tip"], minlength=nb) for p in Z}
    x = (np.bincount(bins, weights=blk.astype(float)) / np.bincount(bins)) / 1e6
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.9), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02, wspace=0.06)
    ax = axs[0]
    for p in ["oracle", "threshold", "lsm"]:
        s_ = 100 * (1 - cost[p] / cost["immediate"])
        if p == "oracle":
            ax.plot(x[keep], s_[keep], color=COL[p], lw=1.1, ls=(0, (4, 2)), dash_capstyle="butt")
        else:
            ax.plot(x[keep], s_[keep], color=COL[p], lw=1.2, marker=MK[p], ms=3.2)
    ax.axhline(0, color=fs.INK, lw=0.6, zorder=1)
    ax.set_xlabel("block (millions), 30-day bins"); ax.set_ylabel("saving vs immediate (%)")
    ax.set_ylim(-1.5, 4.5)
    panel(ax, "(a)")
    ax = axs[1]
    Kk = 10; steps = np.arange(1, Kk + 1)
    for i, p in enumerate(["threshold", "lsm"]):
        js = Z[p]["jstar"].astype(int)
        frac = np.bincount(js, minlength=Kk + 1)[1:] / len(js) * 100
        lollipop(ax, steps + (i - 0.5) * 0.36, frac, COL[p], MK[p])
    ax.set_xlabel("broadcast step $j^\\star$"); ax.set_ylabel("decisions (%)"); ax.set_xticks([1, 4, 7, 10])
    ax.set_xlim(0.4, 10.6); ax.set_ylim(0, 33)
    panel(ax, "(b)")
    handles = [Line2D([], [], color=COL["oracle"], lw=1.1, ls=(0, (4, 2)), label=LBL["oracle"]),
               Line2D([], [], color=COL["threshold"], lw=1.2, marker="o", ms=3.2, label=LBL["threshold"]),
               Line2D([], [], color=COL["lsm"], lw=1.2, marker="s", ms=3.2, label=LBL["lsm"])]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False,
               handlelength=2.2, columnspacing=1.6, borderaxespad=0.0)
    save(fig, "fig_time.pdf")
print("figures written")
