#!/usr/bin/env python3
r"""Independent recomputation of the numbers printed in the manuscript.

This script does NOT import code/write_numbers.py.  It recomputes the printed numbers with its own code from
  * the per-decision arrays  results/<chain>/arrays_p25_k3_a0.1.npz  (inclusion indicators, tips, labels, states,
    timestamps of every test decision in the main setting),
  * the raw data  data/<chain>_fees.npz, data/<chain>_fees_meta.json, data/<chain>_headers.json,
  * the per-setting result files  results/<chain>/cell_*.json  (36 settings; per-state inclusion rates are
    re-aggregated here), results/<chain>/stats_primary.json, results/<chain>/sens_primary.json,
    results/timing.json, results/geth_check.json, results/provider_check_eth.txt,
and compares each value with manuscript/numbers.tex.  A printed value passes when it equals the recomputed
value up to the rounding of the printed digits.  The day/hour-block bootstrap is re-run with a different seed;
its interval end points are compared with a Monte-Carlo tolerance (20% of the interval width).

Output: review/recompute_check.tsv (one row per check) and a summary on stdout.  Exit code 1 on any failure.
"""
import json, re, sys, glob
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
ALPHA, LVL = 0.1, 0.9
EPS = {"eth": 1e-3, "base": 1e-5}           # log offset per chain (Sect. 4; code/core.py EPS_CHAIN)

# ------------------------------------------------------------------ printed values
NUM = {}
for line in (MS / "numbers.tex").read_text().splitlines():
    mm = re.match(r"\\defres\{([^}]*)\}\{(.*?)\}\s+%", line)
    if mm:
        NUM[mm.group(1)] = mm.group(2)

files = re.findall(r"\\input\{([^}]*)\}", (MS / "main.tex").read_text())
texts = []
for f in files:
    p = MS / f
    if p.name == "numbers.tex" or not p.exists():
        continue
    t = p.read_text(); texts.append(t)
    texts += [(MS / g).read_text() for g in re.findall(r"\\input\{([^}]*)\}", t) if (MS / g).exists()]
texts.append((ROOT / "figures_src" / "fig_overview.tex").read_text())
USED = sorted(set(k for t in texts for k in re.findall(r"\\res\{([^}]*)\}", t)))

ROWS = []


def parse(s):
    t = s.replace("$-$", "-").replace("$<$", "<").replace("{,}", "").replace("\\,", "").strip()
    lt = t.startswith("<")
    t = t.lstrip("<")
    dec = len(t.split(".")[1]) if "." in t else 0
    return float(t), dec, lt


def check(key, val, src, kind="num", tol=None):
    """kind: num (rounding of the printed digits), str (exact), lt (printed '<x' must hold), mc (tolerance tol)."""
    if key not in NUM:
        ROWS.append((key, "MISSING", str(val), "FAIL", src)); return
    s = NUM[key]
    if kind == "str":
        ok = s == str(val)
    else:
        v, dec, lt = parse(s)
        if lt:
            ok = val < v
        elif kind == "mc":
            ok = abs(v - val) <= tol + 0.5 * 10 ** (-dec)
        else:
            ok = abs(v - val) <= 0.5 * 10 ** (-dec) * (1 + 1e-6) + 1e-12
    ROWS.append((key, s, f"{val:.6g}" if isinstance(val, (float, np.floating)) else str(val), "ok" if ok else "FAIL", src))


def info(key, val, src):
    ROWS.append((key, "-", str(val), "info", src))


def pp(x):
    return 100.0 * x


# ------------------------------------------------------------------ A. main setting from per-decision arrays
MAIN = ["geth", "last", "ema", "const", "rollq", "lqr_raw", "gbm_raw", "split_conf", "aci", "qt", "rc6_qt", "rc3_qt",
        "rc6_aci"] + [f"dtaci_s{s}" for s in range(5)]
ARR = {}
for ch, pre in [("eth", "e"), ("base", "b")]:
    src = f"results/{ch}/arrays_p25_k3_a0.1.npz"
    a = np.load(ROOT / src)
    Y = a["Y"]; m = a["test"] & ~np.isnan(Y)
    Ym = Y[m]; g = a["g6"][m].astype(int); ts = a["ts"][m]; blk = a["block"][m]
    n = len(Ym); eps = EPS[ch]
    h = np.array(json.loads((ROOT / "data" / f"{ch}_headers.json").read_text())["headers"], dtype=float)
    meta = json.loads((ROOT / "data" / f"{ch}_fees_meta.json").read_text())
    if ch == "eth":
        dt = pd.to_datetime(ts, unit="s", utc=True)
        per = dt.year.values * 10 + dt.quarter.values
    else:
        t0 = np.interp(meta["first_block"], h[:, 0], h[:, 1])
        per = ((ts - t0) // (6 * 3600)).astype(int)
    R = {}
    for nm in MAIN:
        cov = a["cov_" + nm][m].astype(bool)
        tip = a[nm][m].astype(np.float64)
        st_n = np.bincount(g, minlength=6); st_c = np.bincount(g, weights=cov, minlength=6)
        st = st_c / st_n
        r3 = np.array([cov[g // 2 == r].mean() for r in range(3)])
        pu = np.unique(per); pc = np.array([cov[per == u_].mean() for u_ in pu])
        nw = n // 300; wc = cov[: nw * 300].reshape(nw, 300).mean(axis=1)
        dlog = np.log(Ym + eps) - np.log(tip + eps)
        R[nm] = dict(cov=cov.mean(), st=st, st_n=st_n, sgap=np.max(np.abs(st - LVL)),
                     short=max(0.0, np.max(LVL - st)), rgap=np.max(np.abs(r3 - LVL)), spike=cov[g % 2 == 1].mean(),
                     qgap=np.max(np.abs(pc - LVL)), wfail=np.mean(wc < LVL - 0.10), tip=tip.mean(),
                     pin=np.mean(np.where(dlog >= 0, LVL * dlog, (LVL - 1) * dlog)),
                     cov_tipcheck=np.mean((np.rint(tip * 1e9) >= np.rint(Ym * 1e9)) == cov))
    R["dtaci"] = {k: np.mean([R[f"dtaci_s{s}"][k] for s in range(5)], axis=0)
                  for k in ["cov", "sgap", "rgap", "spike", "qgap", "wfail", "tip", "pin"]}
    ARR[ch] = dict(R=R, n=n, g=g, ts=ts, blk=blk, Y=Ym, a=a, m=m)
    info(f"{pre}_tip_vs_indicator", f"min share over methods where float32 tip reproduces the stored inclusion "
         f"indicator: {min(R[x]['cov_tipcheck'] for x in MAIN):.6f}", src)
    # main table and text
    for nm in ["geth", "last", "ema", "const", "rollq", "lqr_raw", "gbm_raw", "split_conf", "aci", "dtaci", "qt", "rc6_qt",
               "rc3_qt", "rc6_aci"]:
        k = nm.replace("_", ""); r = R[nm]
        for col, val in [("cov", pp(r["cov"])), ("qgap", pp(r["qgap"])), ("spike", pp(r["spike"])),
                         ("sgap", pp(r["sgap"])), ("rgap", pp(r["rgap"])), ("wfail", pp(r["wfail"])),
                         ("tip", r["tip"]), ("tipm", 1000 * r["tip"]), ("pin", r["pin"])]:
            if f"{pre}{k}{col}" in NUM:
                check(f"{pre}{k}{col}", val, src)
    for nm in ["qt", "aci", "rc6_qt", "dtaci_s0", "rc3_qt", "rc6_aci", "rollq", "split_conf"]:
        check(f"{pre}{nm.replace('_', '')}short", pp(R[nm]["short"]), src)
    gw = int(np.argmin(R["qt"]["st"]))
    for nm in ["qt", "aci", "rc6_qt", "dtaci_s0"]:
        check(f"{pre}worst{nm.replace('_', '')}", pp(R[nm]["st"][gw]), src + f" (state {gw}, lowest QT inclusion)")
    for nm in ["qt", "aci", "rc6_qt"]:
        k = nm.replace("_", "")
        for s in range(6):
            check(f"{pre}st{k}{s}", pp(R[nm]["st"][s]), src)
        check(f"{pre}st{k}min", pp(R[nm]["st"].min()), src); check(f"{pre}st{k}max", pp(R[nm]["st"].max()), src)
    sh = R["qt"]["st_n"] / n
    for s in range(6):
        check(f"{pre}stateshare{s}", pp(sh[s]), src)
    for o in ["qt", "aci"]:
        check(f"{pre}tiprel{o}", pp(R["rc6_qt"]["tip"] / R[o]["tip"] - 1), src)
    check(f"{pre}zeroshare", pp(np.mean(Ym == 0)), src + " share of zero labels")
    check(f"{ch}_test_n_m", n / 1e6, src + " number of test decisions / 1e6")
    check(f"{ch}_test_days", (ts.max() - ts.min()) / 86400, src + " span of test decisions, days") \
        if ch == "base" else check(f"{ch}_test_days", round((ts.max() - ts.min()) / 86400), src + " span, days")
    # H1/H2 on the main setting (pre-registered)
    check(f"{pre}honemaxgap", pp(max(abs(R[x]["cov"] - LVL) for x in ["qt", "aci", "rc6_qt", "dtaci"])), src + " H1")
    check(f"{pre}honerawq", pp(max(R[x]["qgap"] for x in ["geth", "last", "ema", "const"])), src + " H1")
    for o in ["qt", "aci"]:
        check(f"{pre}htworedr{o}", pp(1 - R["rc6_qt"]["rgap"] / R[o]["rgap"]), src + " H2 regime-gap reduction")
        if f"{pre}htworeds{o}" in NUM:
            check(f"{pre}htworeds{o}", pp(1 - R["rc6_qt"]["sgap"] / R[o]["sgap"]), src)
    # literal claim in the text: RCQT 90.0% in each Ethereum state
    if ch == "eth":
        ok = all(abs(pp(x) - 90.0) < 0.05 for x in R["rc6_qt"]["st"])
        ROWS.append(("literal:eth_rc6_all_states_90.0", "90.0 in each of six states",
                     ",".join(f"{pp(x):.3f}" for x in R["rc6_qt"]["st"]), "ok" if ok else "FAIL", src))

# ------------------------------------------------------------------ B. monthly series and case window (Ethereum)
E = ARR["eth"]; src = "results/eth/arrays_p25_k3_a0.1.npz"
mon = pd.to_datetime(E["ts"], unit="s", utc=True).strftime("%Y-%m").values
check("enmonths", len(np.unique(mon)), src, "num")
for nm in ["geth", "const", "gbm_raw", "split_conf", "rc6_qt"]:
    cov = E["a"]["cov_" + nm][E["m"]].astype(float)
    mc = pd.Series(cov).groupby(mon).mean()
    check(f"emonmin{nm.replace('_', '')}", pp(mc.min()), src + " monthly min")
    check(f"emonmax{nm.replace('_', '')}", pp(mc.max()), src + " monthly max")
q90 = pd.Series(E["Y"]).groupby(mon).quantile(0.9)
check("eq90Ymax", q90.max(), src); check("eq90Ymin", q90.min(), src); check("eq90Yratio", q90.max() / q90.min(), src)
dd = np.load(ROOT / "data" / "eth_fees.npz")
idx = np.searchsorted(dd["block"], E["blk"]); assert np.all(dd["block"][idx] == E["blk"])
nb = dd["next_base"][idx]; i = int(np.argmax(nb)); lo = max(0, i - 150)
check("case_maxbase", float(nb[i]), "data/eth_fees.npz next_base at test decisions")
for nm in ["qt", "rc6_qt"]:
    check(f"case_cov_{nm.replace('_', '')}", pp(E["a"]["cov_" + nm][E["m"]][lo:lo + 300].mean()), src + " 300 decisions around max base fee")

# ------------------------------------------------------------------ C. all 36 settings (cell JSONs, re-aggregated)
cells = {}
for f in glob.glob(str(ROOT / "results" / "*" / "cell_*.json")):
    r = json.loads(Path(f).read_text()); c = r["cell"]
    cells[(c["chain"], c["p"], c["k"], c["alpha"])] = r
check("n_cells_done", len(cells), "results/*/cell_*.json")


def short(mm, a_):
    return max(0.0, max(1 - a_ - v for v in mm["g6_cov"].values()))


exceed = []
for ch, pre in [("eth", "e"), ("base", "b")]:
    keys = sorted(k for k in cells if k[0] == ch)
    assert len(keys) == 18
    src = f"results/{ch}/cell_*.json (18 settings)"
    sf = {nm: np.array([short(cells[k]["methods"][nm], k[3]) for k in keys]) for nm in ["qt", "rc6_qt"]}
    kk = np.array([k[2] for k in keys]); long_ = kk > 1
    check(f"{pre}gridshortmaxrc", pp(sf["rc6_qt"].max()), src)
    check(f"{pre}gridshortminqt", pp(sf["qt"].min()), src)
    check(f"{pre}gridshortmaxqt", pp(sf["qt"].max()), src)
    check(f"{pre}gridshortmaxrckone", pp(sf["rc6_qt"][~long_].max()), src + " k=1")
    check(f"{pre}gridshortmaxrcklong", pp(sf["rc6_qt"][long_].max()), src + " k in {3,10}")
    check(f"{pre}gridshortmaxqtklong", pp(sf["qt"][long_].max()), src + " k in {3,10}")
    check(f"{pre}gridshortwinsklong", int(np.sum(sf["rc6_qt"][long_] < sf["qt"][long_])), src + " k in {3,10}")
    check(f"{pre}gridshortwins", int(np.sum(sf["rc6_qt"] < sf["qt"])), src)
    check(f"{pre}gridminstaten", min(min(cells[k]["methods"]["qt"]["g6_n"].values()) for k in keys), src)
    check(f"{pre}gridmaxgapall", pp(max(abs(cells[k]["methods"][nm]["coverage"] - (1 - k[3]))
                                        for k in keys for nm in ["qt", "rc6_qt", "aci"])), src)
    tr = np.array([cells[k]["methods"]["rc6_qt"]["mean_tip"] / cells[k]["methods"]["qt"]["mean_tip"] for k in keys])
    check(f"{pre}gridtipmed", pp(np.median(tr) - 1), src); check(f"{pre}gridtipmin", pp(tr.min() - 1), src)
    check(f"{pre}gridtipmax", pp(tr.max() - 1), src)
    for k in keys:
        for nm in ["qt", "rc6_qt", "aci", "dtaci_s0"]:
            gap = abs(cells[k]["methods"][nm]["coverage"] - (1 - k[3]))
            if gap > 0.01:
                exceed.append((ch, k, nm, gap))
    # consistency of the main-setting cell JSON with the per-decision arrays
    r = cells[(ch, 25, 3, 0.1)]
    dif = max(abs(r["methods"][nm]["coverage"] - ARR[ch]["R"][nm]["cov"]) for nm in MAIN)
    ROWS.append((f"consistency:{ch}_cell_vs_arrays", "max |coverage diff| < 1e-12", f"{dif:.3g}",
                 "ok" if dif < 1e-12 else "FAIL", f"results/{ch}/cell_p25_k3_a0.1.json vs arrays npz"))
src = "results/*/cell_*.json (36 settings x QT, RCQT, ACI, DtACI seed 0)"
check("hone_nexceed", len(exceed), src)
check("hone_nexceed_dtaci", sum(e[2] == "dtaci_s0" for e in exceed), src)
check("hone_exceed_max", pp(max(e[3] for e in exceed)), src)
check("hone_exceed_k", ",".join(sorted(set(str(e[1][2]) for e in exceed))), src, "str")
info("hone_exceed_list", "; ".join(f"{c} p{k[1]} k{k[2]} a{k[3]} {nm} {pp(gp):.2f}" for c, k, nm, gp in exceed), src)

# ------------------------------------------------------------------ D. pluggability and H3 (main-setting cell JSON)
for ch, pre in [("eth", "e"), ("base", "b")]:
    src = f"results/{ch}/cell_p25_k3_a0.1.json"
    M = cells[(ch, 25, 3, 0.1)]["methods"]
    bps = [("geth", "geth"), ("last", "last"), ("ema", "ema"), ("lqr", "lqr_raw"), ("gbm", "gbm_raw")]
    rc = lambda b: "rc6_qt" if b == "gbm" else f"rc6_qt@{b}"
    qn = lambda b: "qt" if b == "gbm" else f"qt@{b}"
    sg = lambda mm: max(abs(v - LVL) for v in mm["g6_cov"].values())
    for b, raw in bps:
        check(f"{pre}pl{b}rawcov", pp(M[raw]["coverage"]), src)
        check(f"{pre}plrawpin{b}", M[raw]["pinball_log"], src)
        for tag, nm in [("qt", qn(b)), ("rc", rc(b))]:
            check(f"{pre}pl{b}{tag}sgap", pp(sg(M[nm])), src)
            tk = f"{pre}pl{b}{tag}tip" if ch == "eth" else f"{pre}pl{b}{tag}tipm"
            check(tk, M[nm]["mean_tip"] * (1 if ch == "eth" else 1000), src)
    for b in ["geth", "last"]:
        check(f"{pre}plratio{b}", M[rc(b)]["mean_tip"] / M["rc6_qt"]["mean_tip"], src)
    good = [M[rc(b)]["mean_tip"] for b in ["ema", "lqr", "gbm"]]
    check(f"{pre}plspreadgood", pp(max(good) / min(good) - 1), src)
    check(f"{pre}plrcwins", sum(sg(M[rc(b)]) < sg(M[qn(b)]) for b, _ in bps), src)
    x = pd.Series([M[raw]["pinball_log"] for _, raw in bps]).rank()
    y = pd.Series([M[rc(b)]["mean_tip"] for b, _ in bps]).rank()
    check(f"{pre}hthreerho", float(np.corrcoef(x, y)[0, 1]), src + " Spearman (Pearson of ranks)")
    allw = [M[rc(b)] for b, _ in bps] + [M[qn(b)] for b, _ in bps]
    if f"{pre}hthreemaxgap" in NUM:
        check(f"{pre}hthreemaxgap", pp(max(abs(w["coverage"] - LVL) for w in allw)), src)
    info(f"{pre}H3_all_wrapped_at_target", f"max |overall gap| of 10 wrapped runs = "
         f"{pp(max(abs(w['coverage'] - LVL) for w in allw)):.3f} pp", src)

# ------------------------------------------------------------------ E. Proposition 1 bound
for ch, pre in [("eth", "e"), ("base", "b")]:
    src = f"results/{ch}/cell_p25_k3_a0.1.json bound (B, eta, k, q_start) + arrays npz"
    b = cells[(ch, 25, 3, 0.1)]["bound"]; R = ARR[ch]["R"]["rc6_qt"]
    B, eta, k = b["B"], b["eta"], b["k"]
    sl = []
    for s in range(6):
        gs = b["groups"][str(s)]
        n_s = int(R["st_n"][s]); assert n_s == gs["n"]
        lb = 1 - ALPHA - (B - gs["q_start"] + k * eta * (1 - ALPHA)) / (eta * n_s)
        key = f"{pre}bound{s}"
        if key in NUM:
            if lb > 0:
                check(key, pp(lb), src)
            else:
                check(key, "vacuous", src, "str")
        check(f"{pre}boundn{s}", n_s, src)
        check(f"{pre}boundreal{s}", pp(R["st"][s]), src)
        if R["st"][s] < lb - 1e-12:
            ROWS.append((f"bound_violation:{ch}{s}", "-", f"{R['st'][s]} < {lb}", "FAIL", src))
        if lb > 0:
            sl.append(R["st"][s] - lb)
    check(f"{pre}boundB", B, src)
    check(f"{pre}boundslack", pp(max(sl)), src)
    check(f"{pre}needfive", round(B / (eta * 0.05), -2), src)
    check(f"{pre}boundeta", eta, src)

# ------------------------------------------------------------------ F. bootstrap (re-run with another seed)
for ch, pre in [("eth", "e"), ("base", "b")]:
    src = f"results/{ch}/arrays_p25_k3_a0.1.npz, block bootstrap re-run (seed 2027)"
    X = ARR[ch]; a = X["a"]; m = X["m"]; g = X["g"]
    unit = 86400 if ch == "eth" else 3600
    u_ = ((X["ts"] - X["ts"].min()) // unit).astype(np.int64); nb_ = u_.max() + 1
    agg = {}
    for nm in ["rc6_qt", "qt", "aci", "dtaci_s0", "rc3_qt", "rollq", "split_conf"]:
        cov = a["cov_" + nm][m].astype(float); tip = a[nm][m].astype(np.float64)
        idx = u_ * 6 + g
        agg[nm] = dict(n=np.bincount(idx, minlength=nb_ * 6).reshape(nb_, 6),
                       c=np.bincount(idx, weights=cov, minlength=nb_ * 6).reshape(nb_, 6),
                       t=np.bincount(u_, weights=tip, minlength=nb_))
    rng = np.random.default_rng(2027)
    W = np.stack([np.bincount(rng.integers(0, nb_, nb_), minlength=nb_) for _ in range(1000)]).astype(float)
    W = np.vstack([np.ones(nb_), W])                       # row 0 = original sample

    def stat(o):
        n6 = W @ o["n"]; c6 = W @ o["c"]
        return dict(max_g6_gap=np.max(np.abs(c6 / n6 - LVL), axis=1), cov_gap=np.abs(c6.sum(1) / n6.sum(1) - LVL),
                    mean_tip=(W @ o["t"]) / n6.sum(1))
    S = {nm: stat(o) for nm, o in agg.items()}
    J = json.loads((ROOT / "results" / ch / "stats_primary.json").read_text())["comparisons"]
    for st in ["max_g6_gap", "mean_tip", "cov_gap"]:
        for o in ["qt", "aci", "dtaci_s0", "rc3_qt", "rollq", "split_conf"]:
            if st == "mean_tip":
                d = (S["rc6_qt"][st] / S[o][st] - 1) * 100
            else:
                d = (S["rc6_qt"][st] - S[o][st]) * 100
            kb = f"{pre}bs{st.replace('_', '')}{o.replace('_', '')}"
            lo_, hi_ = np.quantile(d[1:], [0.025, 0.975]); tol = 0.2 * (hi_ - lo_)
            if kb + "d" in NUM:
                check(kb + "d", d[0], src + " point estimate")
                check(kb + "lo", lo_, src + " 2.5% (MC tolerance)", "mc", tol)
                check(kb + "hi", hi_, src + " 97.5% (MC tolerance)", "mc", tol)
            ok_pt = abs(J[st][o]["delta"] - d[0]) < 1e-6 * max(1, abs(d[0]))
            ROWS.append((f"consistency:{ch}_{st}_{o}_delta", f"{J[st][o]['delta']:.6g}", f"{d[0]:.6g}",
                         "ok" if ok_pt else "FAIL", f"results/{ch}/stats_primary.json vs recomputed point"))
        # Holm correction recomputed from the stored raw p-values
        ps = {o: J[st][o]["p"] for o in J[st]}
        order = sorted(ps, key=lambda o: ps[o]); run = 0.0; holm = {}
        for i_, o in enumerate(order):
            run = max(run, min(1.0, (len(order) - i_) * ps[o])); holm[o] = run
        mp = max(holm.values()); kb = f"{pre}bs{st.replace('_', '')}maxp"
        if kb in NUM:
            check(kb, mp if mp >= 2.0 / 1000 else 0.0, f"results/{ch}/stats_primary.json raw p, Holm recomputed",
                  "lt" if NUM[kb].startswith("$<$") else "num")

# ------------------------------------------------------------------ G. ablation and step-size sensitivity
for ch, pre in [("eth", "e"), ("base", "b")]:
    src = f"results/{ch}/sens_primary.json"
    Sj = json.loads((ROOT / src).read_text())
    grid = Sj["eta_grid"]; seltips = []
    for vn, V in Sj["variants"].items():
        sel = min(grid, key=lambda e: V["by_eta"][str(e)]["dev_pinball"])
        ROWS.append((f"selection:{ch}_{vn}", str(V["selected_eta"]), str(sel),
                     "ok" if abs(sel - V["selected_eta"]) < 1e-12 else "FAIL", src + " argmin dev pinball"))
        for tag, e in [("", sel)] + [(c, e) for c, e in zip("abcd", grid)]:
            T = V["by_eta"][str(e)]["test"]
            stv = np.array(list(T["g6_cov"].values()))
            base = f"{pre}ab{vn}" if tag == "" else f"{pre}eta{vn}{tag}"
            for col, val in [("sgap", pp(np.max(np.abs(stv - LVL)))), ("short", pp(max(0.0, np.max(LVL - stv)))),
                             ("wfail", pp(T["window_fail"])), ("tip", T["mean_tip"]), ("tipm", 1000 * T["mean_tip"])]:
                if base + col in NUM:
                    check(base + col, val, src + f" eta={e}")
        seltips.append(V["by_eta"][str(sel)]["test"]["mean_tip"])
    check(f"{pre}abtipspread", pp(max(seltips) / min(seltips) - 1), src)
    Vb = Sj["variants"]["both"]["by_eta"]
    check(f"{pre}etatipspread", pp(Vb[str(grid[-1])]["test"]["mean_tip"] / Vb[str(grid[0])]["test"]["mean_tip"] - 1), src)
    rp = Sj["reproduction"]
    check(f"{pre}reprook", "yes" if all(x["cov_identical"] and x["max_rel_tip_diff"] == 0 for x in rp.values()) else "NO",
          src, "str")
    # the selected 'both' variant must be the RCQT run of the main setting
    sb = Vb[str(Sj["variants"]["both"]["selected_eta"])]["test"]; Rr = ARR[ch]["R"]["rc6_qt"]
    ok = abs(sb["coverage"] - Rr["cov"]) < 1e-12 and abs(sb["mean_tip"] / Rr["tip"] - 1) < 1e-6
    ROWS.append((f"consistency:{ch}_sens_both_vs_main", "same run", f"cov {sb['coverage']:.6f} vs {Rr['cov']:.6f}",
                 "ok" if ok else "FAIL", src + " vs arrays npz"))

# ------------------------------------------------------------------ H. data description, provider check, geth check, timing
for ch in ["eth", "base"]:
    src = f"data/{ch}_fees.npz + data/{ch}_fees_meta.json + data/{ch}_headers.json"
    meta = json.loads((ROOT / "data" / f"{ch}_fees_meta.json").read_text())
    h = np.array(json.loads((ROOT / "data" / f"{ch}_headers.json").read_text())["headers"], dtype=float)
    blocks = np.load(ROOT / "data" / f"{ch}_fees.npz")["block"]
    assert blocks[0] == meta["first_block"] and blocks[-1] == meta["last_block"]
    check(f"{ch}_n_blocks_m", len(blocks) / 1e6, src)
    tsf = np.interp(blocks[0], h[:, 0], h[:, 1]); tsl = np.interp(blocks[-1], h[:, 0], h[:, 1])
    day = lambda t: pd.Timestamp(t, unit="s", tz="UTC").strftime("%Y-%m-%d")
    check(f"{ch}_first_date", day(tsf), src, "str"); check(f"{ch}_last_date", day(tsl), src, "str")
    check(f"{ch}_n_days", (tsl - tsf) / 86400, src)
    check(f"{ch}_block_time", (h[-1, 1] - h[0, 1]) / (h[-1, 0] - h[0, 0]), src)
    if ch == "eth":
        check("eth_gaslimit_first", h[0, 2] / 1e6, src); check("eth_gaslimit_last", h[-1, 2] / 1e6, src)
        # train/dev lengths from the split boundaries stated in the preregistration (blocks) and the headers
        for nm, lo_, hi_ in [("train", 18_800_000, 19_100_000), ("dev", 19_100_000, 19_426_587)]:
            check(f"eth_{nm}_days", round((np.interp(hi_ - 1, h[:, 0], h[:, 1]) - np.interp(lo_, h[:, 0], h[:, 1])) / 86400), src)
    else:
        lo0 = meta["first_block"]
        for nm, lo_, hi_ in [("train", lo0, lo0 + 432_000), ("dev", lo0 + 432_000, lo0 + 604_800)]:
            check(f"base_{nm}_days", (np.interp(hi_ - 1, h[:, 0], h[:, 1]) - np.interp(lo_, h[:, 0], h[:, 1])) / 86400, src)
pc = [l.split("\t") for l in (ROOT / "results" / "provider_check_eth.txt").read_text().splitlines()
      if l.strip() and not l.startswith("#")]
check("prov_n_chunks", len(set(x[0] for x in pc)), "results/provider_check_eth.txt")
check("prov_n_providers", len(set(x[1] for x in pc)), "results/provider_check_eth.txt")
mis = [int(re.search(r"reward_mismatches=(\d+)/", x[2]).group(1)) for x in pc if "reward_mismatches" in x[2]]
check("prov_mismatch", sum(mis), "results/provider_check_eth.txt")
info("prov_responses", f"{len(mis)} compared responses, {sum('no-response' in x[2] for x in pc)} without response",
     "results/provider_check_eth.txt")
G = json.loads((ROOT / "results" / "geth_check.json").read_text())
check("gethchk_n", len(G), "results/geth_check.json")
check("gethchk_eq", sum(x["approx_gwei"] == x["exact_gwei"] for x in G), "results/geth_check.json")
if "gethchk_ge" in NUM:
    check("gethchk_ge", sum(x["approx_gwei"] >= x["exact_gwei"] for x in G), "results/geth_check.json")
T = json.loads((ROOT / "results" / "timing.json").read_text())
check("time_n", T["n_decisions"], "results/timing.json")
for nm in ["rcqt", "aci", "dtaci"]:
    check(f"time_{nm}_ns", 1000 * T[f"{nm}_us_per_decision"], "results/timing.json")

# ------------------------------------------------------------------ I. statements in the text that are not single keys
def claim(name, ok, detail, src):
    ROWS.append((f"claim:{name}", "-", detail, "ok" if ok else "FAIL", src))


for ch, pre in [("eth", "e"), ("base", "b")]:
    R = ARR[ch]["R"]; src = f"results/{ch}/arrays_p25_k3_a0.1.npz"
    sh = R["qt"]["st_n"] / ARR[ch]["n"]
    check(f"{pre}sharerisefull", pp(sh[2:].sum()), src + " states 2-5")
    check(f"{pre}dtaciwfailmax", pp(max(R[f"dtaci_s{s}"]["wfail"] for s in range(5))), src + " max over 5 seeds")
    tbl = ["geth", "last", "ema", "const", "rollq", "lqr_raw", "gbm_raw", "split_conf", "aci", "qt"] + \
          [f"dtaci_s{s}" for s in range(5)]
    if ch == "eth":
        claim("eth_rcqt_lowest_pinball", R["rc6_qt"]["pin"] < min(R[x]["pin"] for x in tbl),
              f"RCQT {R['rc6_qt']['pin']:.5f} vs best other {min(R[x]['pin'] for x in tbl):.5f}", src)
        claim("eth_qt_overpays_fall_underpays_risespike",
              int(np.argmax(R["qt"]["st"])) == 0 and int(np.argmin(R["qt"]["st"])) == 3,
              f"QT argmax state {int(np.argmax(R['qt']['st']))}, argmin {int(np.argmin(R['qt']['st']))}", src)
        claim("eth_min_state_is_full_spike", int(np.argmin(R["qt"]["st_n"])) == 5, f"{R['qt']['st_n'].tolist()}", src)
    else:
        st = R["qt"]["st"]
        claim("base_qt_spike_under_rise_full_over", all(st[[1, 3, 5]] < LVL) and all(st[[2, 4]] > LVL),
              ",".join(f"{pp(x):.2f}" for x in st), src)
        five = [pp(R["rc6_qt"]["st"][s]) for s in range(6) if s != 4]
        claim("base_rcqt_five_states_89.9_to_90.0", all(89.85 <= x < 90.05 for x in five),
              ",".join(f"{x:.3f}" for x in five), src)
    claim(f"{ch}_qt_aci_period_gap_below_0.1pp", max(R["qt"]["qgap"], R["aci"]["qgap"]) < 0.001,
          f"QT {pp(R['qt']['qgap']):.4f} pp, ACI {pp(R['aci']['qgap']):.4f} pp", src)
    claim(f"{ch}_qt_aci_overall_90.00", all(abs(pp(R[x]["cov"]) - 90.0) < 0.005 for x in ["qt", "aci"]),
          f"QT {pp(R['qt']['cov']):.4f}, ACI {pp(R['aci']['cov']):.4f}", src)
    claim(f"{ch}_h2_tip_change_at_most_5pct", all(abs(R["rc6_qt"]["tip"] / R[o]["tip"] - 1) <= 0.05 for o in ["qt", "aci"]),
          "RCQT tip vs QT, ACI", src)
E = ARR["eth"]
mc = pd.Series(E["a"]["cov_qt"][E["m"]].astype(float)).groupby(mon).mean()
claim("eth_qt_monthly_89.9_to_90.1", 89.9 <= round(pp(mc.min()), 1) and round(pp(mc.max()), 1) <= 90.1,
      f"QT monthly {pp(mc.min()):.3f}..{pp(mc.max()):.3f}", "results/eth/arrays_p25_k3_a0.1.npz")
for ch in ["eth", "base"]:
    keys = sorted(k for k in cells if k[0] == ch); src = f"results/{ch}/cell_*.json"
    g2 = [max(abs(v - (1 - k[3])) for v in cells[k]["methods"]["rc6_qt"]["g6_cov"].values()) for k in keys]
    fr = []
    for k in keys:
        mm = cells[k]["methods"]["rc6_qt"]; N = sum(mm["g6_n"].values())
        fr.append(max(abs(mm["g6_cov"][s] - (1 - k[3])) for s in mm["g6_n"] if mm["g6_n"][s] / N >= 0.05))
    if ch == "eth":
        claim("eth_rcqt_two_sided_state_gap_all18", pp(max(g2)) < 0.165, f"max {pp(max(g2)):.3f} pp", src)
    claim(f"{ch}_rcqt_frequent_states_close_all18", pp(max(fr)) < 0.1, f"max two-sided gap in states >=5% share {pp(max(fr)):.3f} pp", src)
    if ch == "base":
        k1 = [k for k in keys if k[2] == 1]
        ws = []
        for k in k1:
            mm = cells[k]["methods"]["rc6_qt"]
            sfs = {s: 1 - k[3] - v for s, v in mm["g6_cov"].items()}
            ws.append((max(sfs, key=sfs.get), max(sfs.values())))
        claim("base_k1_shortfall_in_full_states", all(s in ("4", "5") and v > 0.05 for s, v in ws), str(ws), src)
        qk1 = max(short(cells[k]["methods"]["qt"], k[3]) for k in k1)
        info("base_k1_max_qt_shortfall", f"{pp(qk1):.2f} pp (RCQT max {pp(max(v for _, v in ws)):.2f} pp)", src)
claim("h1_exceed_all_dtaci_k10_eth", all(e[0] == "eth" and e[1][2] == 10 and e[2] == "dtaci_s0" for e in exceed),
      f"{len(exceed)} runs", "results/*/cell_*.json")
Mx = cells[("eth", 25, 3, 0.1)]["methods"]
claim("eth_lqr_cheaper_than_gbm_wrapped", Mx["rc6_qt@lqr"]["mean_tip"] < Mx["rc6_qt"]["mean_tip"],
      f"{Mx['rc6_qt@lqr']['mean_tip']:.5f} < {Mx['rc6_qt']['mean_tip']:.5f}", "results/eth/cell_p25_k3_a0.1.json")
for ch in ["eth", "base"]:
    M = cells[(ch, 25, 3, 0.1)]["methods"]
    w = [M[x] for x in M if x.startswith("qt@") or x.startswith("rc6_qt@")] + [M["qt"], M["rc6_qt"]]
    claim(f"{ch}_all_wrapped_90.0", len(w) == 10 and all(abs(pp(x["coverage"]) - 90.0) < 0.05 for x in w),
          f"{len(w)} wrapped runs", f"results/{ch}/cell_p25_k3_a0.1.json")
claim("geth_approx_never_below_exact", all(x["approx_gwei"] >= x["exact_gwei"] for x in G), "12 samples", "results/geth_check.json")
td = (E["ts"].max() - E["ts"].min()) / 86400
claim("eth_test_2.7_years", round(td / 365.25, 1) == 2.7, f"{td / 365.25:.3f} years", "results/eth/arrays_p25_k3_a0.1.npz")
claim("q90_three_orders_of_magnitude", 3 <= np.log10(q90.max() / q90.min()) < 4, f"log10 ratio {np.log10(q90.max() / q90.min()):.2f}",
      "results/eth/arrays_p25_k3_a0.1.npz")
hb = np.array(json.loads((ROOT / "data" / "base_headers.json").read_text())["headers"], dtype=float)
bt = (hb[-1, 1] - hb[0, 1]) / (hb[-1, 0] - hb[0, 0])
claim("base_300_blocks_one_minute", abs(300 * bt - 60) < 6, f"300 blocks = {300 * bt:.1f} s", "data/base_headers.json")
check("prov_n_responses", len(mis), "results/provider_check_eth.txt")

sys.path.insert(0, str(ROOT / "code"))
import core  # noqa: E402  (feature builder of the experiments; only its column count is used here)
core.set_chain("base")
_X, _ref, _names = core.features(core.load("base"), 25)
check("n_features", len(_names), "code/core.py features() applied to data/base_fees.npz")
assert _X.shape[1] == len(_names)

# ------------------------------------------------------------------ report
out = ROOT / "review" / "recompute_check.tsv"
with open(out, "w") as fh:
    fh.write("key\tprinted\trecomputed\tstatus\tsource\n")
    for r in ROWS:
        fh.write("\t".join(str(x) for x in r) + "\n")
checked = set(r[0] for r in ROWS if r[3] in ("ok", "FAIL"))
fails = [r for r in ROWS if r[3] == "FAIL"]
used_checked = [k for k in USED if k in checked]
used_unchecked = [k for k in USED if k not in checked]
print(f"checks: {sum(r[3] in ('ok', 'FAIL') for r in ROWS)}  ok: {sum(r[3] == 'ok' for r in ROWS)}  FAIL: {len(fails)}")
print(f"keys used in the manuscript: {len(USED)}; recomputed: {len(used_checked)}; not recomputed: {len(used_unchecked)}")
print("not recomputed (used):", " ".join(used_unchecked))
for r in fails:
    print("FAIL", *r)
for r in ROWS:
    if r[3] == "info":
        print("info", r[0], r[2])
print("written", out.relative_to(ROOT))
sys.exit(1 if fails else 0)
