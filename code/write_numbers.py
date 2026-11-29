#!/usr/bin/env python3
r"""Write manuscript/numbers.tex from result files only.  Every line: \defres{key}{value} % provenance.
Run after run_all.py (both chains), stats.py, geth_check.py and timing.py."""
import json, sys, datetime, glob, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript" / "numbers.tex"
L = []


def put(key, val, prov):
    if not key.startswith("fig") and isinstance(val, str) and val.startswith("-") and len(val) > 1 and val[1].isdigit():
        val = "$-$" + val[1:]          # typographic minus in text
    L.append("\\defres{%s}{%s}  %% %s" % (key, val, prov))


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def fmt_tip(x):
    if x >= 1:
        return f"{x:.2f}"
    if x >= 0.01:
        return f"{x:.4f}"
    return f"{x:.5f}" if x >= 0.001 else f"{x:.6f}"


def sep(n):
    return f"{n:,}".replace(",", "{,}")


cells = {}
for ch in ["eth", "base"]:
    for f in glob.glob(str(ROOT / "results" / ch / "cell_*.json")):
        r = json.loads(Path(f).read_text()); c = r["cell"]
        cells[(ch, c["p"], c["k"], c["alpha"])] = r
put("n_cells_done", len(cells), "count of results/<chain>/cell_*.json files")

# ------------------------------------------------------------------ data description
for ch in ["eth", "base"]:
    meta = json.loads((ROOT / "data" / f"{ch}_fees_meta.json").read_text())
    h = np.array(json.loads((ROOT / "data" / f"{ch}_headers.json").read_text())["headers"], dtype=float)
    fb, lb = meta["first_block"], meta["last_block"]
    tsf = np.interp(fb, h[:, 0], h[:, 1]); tsl = np.interp(lb, h[:, 0], h[:, 1])
    d2s = lambda t: datetime.datetime.fromtimestamp(t, datetime.UTC).strftime("%Y-%m-%d")
    prov = f"data/{ch}_fees_meta.json + data/{ch}_headers.json"
    put(f"{ch}_first_block", sep(fb), prov); put(f"{ch}_last_block", sep(lb), prov)
    put(f"{ch}_n_blocks_m", f"{meta['n_blocks'] / 1e6:.2f}", prov)
    put(f"{ch}_first_date", d2s(tsf), prov); put(f"{ch}_last_date", d2s(tsl), prov)
    put(f"{ch}_n_days", f"{(tsl - tsf) / 86400:.1f}", prov)
    bt = (h[-1, 1] - h[0, 1]) / (h[-1, 0] - h[0, 0])
    put(f"{ch}_block_time", f"{bt:.1f}", prov + " (mean seconds per block)")
    sys.path.insert(0, str(ROOT / "code"))
    import core
    sp = core.SPLITS[ch]
    for nm in ["train", "dev", "test"]:
        lo, hi = sp[nm]; hi = hi if hi is not None else lb + 1
        days = (np.interp(hi - 1, h[:, 0], h[:, 1]) - np.interp(lo, h[:, 0], h[:, 1])) / 86400
        put(f"{ch}_{nm}_days", f"{days:.1f}" if ch == "base" else f"{days:.0f}", prov + f" split {nm} [{lo},{hi})")
        put(f"{ch}_{nm}_n_m", f"{(hi - lo) / 1e6:.2f}", prov + f" split {nm} blocks")
    put(f"{ch}_train_end_date", d2s(np.interp(sp['train'][1], h[:, 0], h[:, 1])), prov)
    if ch == "eth":
        put("eth_gaslimit_first", f"{h[0, 2] / 1e6:.0f}", "data/eth_headers.json gasLimit of first sampled header")
        put("eth_gaslimit_last", f"{h[-1, 2] / 1e6:.0f}", "data/eth_headers.json gasLimit of last sampled header")
    put(f"{ch}_n_chunks", sep(meta["chunks"]), prov)
    put(f"{ch}_n_endpoints", len(meta["endpoints_used"]), prov)

pc = [l for l in (ROOT / "results" / "provider_check_eth.txt").read_text().splitlines() if l and not l.startswith("#")]
put("prov_n_chunks", len(set(l.split("\t")[0] for l in pc)), "results/provider_check_eth.txt")
put("prov_n_providers", len(set(l.split("\t")[1] for l in pc)), "results/provider_check_eth.txt")
put("prov_n_responses", sum(1 for l in pc if "reward_mismatches" in l), "results/provider_check_eth.txt compared responses (others: no response)")
put("prov_mismatch", sum(int(re.search(r"reward_mismatches=(\d+)", l).group(1)) for l in pc if "reward_mismatches" in l),
    "results/provider_check_eth.txt total reward mismatches")

# ------------------------------------------------------------------ main tables (primary cell)
METHODS = ["geth", "last", "ema", "const", "rollq", "lqr_raw", "gbm_raw", "split_conf", "aci", "dtaci", "qt", "rc3_qt",
           "rc6_aci", "rc6_qt"]


def wgap1(m, alpha):
    n = sum(m["g6_n"].values())
    return sum(m["g6_n"][g] / n * abs(m["g6_cov"][g] - (1 - alpha)) for g in m["g6_n"])


def wgap(r, nm):
    a = r["cell"]["alpha"]
    if nm == "dtaci":
        return float(np.mean([wgap1(r["methods"][f"dtaci_s{s}"], a) for s in range(5)]))
    return wgap1(r["methods"][nm], a)


def mget(r, nm, key):
    if nm == "dtaci":
        v = [r["methods"][f"dtaci_s{s}"][key] for s in range(5)]
        return float(np.mean(v)), float(np.std(v))
    return r["methods"][nm][key], None


for ch, pre in [("eth", "e"), ("base", "b")]:
    r = cells.get((ch, 25, 3, 0.1))
    if r is None:
        continue
    prov = f"results/{ch}/cell_p25_k3_a0.1.json (test split, n={r['methods']['qt']['n']} decisions; DtACI mean of 5 seeds)"
    for nm in METHODS:
        k = nm.replace("_", "")
        cov, cov_sd = mget(r, nm, "coverage")
        put(f"{pre}{k}cov", pct(cov, 2), prov)
        if cov_sd is not None:
            put(f"{pre}{k}covsd", pct(cov_sd, 2), prov + " sd over seeds")
        put(f"{pre}{k}qgap", pct(mget(r, nm, "max_quarter_gap")[0], 1), prov + " max |gap| over periods, pp")
        sc = (np.mean([r["methods"][f"dtaci_s{s}"]["spike_cov"]["1"] for s in range(5)]) if nm == "dtaci"
              else r["methods"][nm]["spike_cov"]["1"])
        put(f"{pre}{k}spike", pct(sc, 1), prov + " coverage in tip-spike states")
        put(f"{pre}{k}sgap", pct(mget(r, nm, "g6_maxgap")[0], 1), prov + " max |gap| over 6 states, pp")
        put(f"{pre}{k}rgap", pct(mget(r, nm, "regime_maxgap")[0], 1), prov + " max |gap| over 3 base-fee regimes, pp")
        put(f"{pre}{k}wgap", pct(wgap(r, nm), 2), prov + " decision-weighted mean |state gap|, pp")
        put(f"{pre}{k}wfail", pct(mget(r, nm, "window_fail")[0], 1), prov + " share of 300-block windows below target-10pp")
        tip, tip_sd = mget(r, nm, "mean_tip")
        put(f"{pre}{k}tip", fmt_tip(tip), prov + " mean tip gwei")
        put(f"{pre}{k}tipm", f"{tip * 1000:.3f}", prov + " mean tip in 1e6 wei (Mwei)")
        put(f"{pre}{k}ratio", f"{mget(r, nm, 'median_ratio')[0]:.2f}", prov + " median (c+eps)/(Y+eps)")
        put(f"{pre}{k}pin", f"{mget(r, nm, 'pinball_log')[0]:.3f}", prov + " log pinball")
    sel = r["selected"]
    put(f"{pre}rcsixeta", sel["rc6_qt"]["eta"], prov + " selected eta"); put(f"{pre}qteta", sel["qt"]["eta"], prov + " selected eta")
    put(f"{pre}acigamma", sel["aci"]["gamma"], prov + " selected gamma"); put(f"{pre}rollqW", sep(sel["rollq"]["W"]), prov)
    put(f"{pre}consttip", fmt_tip(sel["const"]["tip"]), prov)
    # relative tip RCQT vs QT, ACI
    for o in ["qt", "aci", "rollq", "gbm_raw"]:
        put(f"{pre}tiprel{o.replace('_', '')}", f"{100 * (r['methods']['rc6_qt']['mean_tip'] / r['methods'][o]['mean_tip'] - 1):+.1f}",
            prov + f" mean tip of RCQT relative to {o}, %")
    # state coverage for figure: qt and rc6 per state
    for nm in ["qt", "rc6_qt", "aci"]:
        v = [r["methods"][nm]["g6_cov"].get(str(g), float("nan")) for g in range(6)]
        put(f"fig_{pre}_states_{nm.replace('_', '')}", ",".join(f"{100 * x:.2f}" for x in v), prov + " coverage per state 0..5")
    SN = ["fall", "fall+spike", "rise", "rise+spike", "full", "full+spike"]
    qc6 = r["methods"]["qt"]["g6_cov"]; gw = min(qc6, key=lambda g: qc6[g])
    put(f"{pre}worststate", SN[int(gw)], prov + " state with the lowest QT inclusion")
    for nm in ["qt", "aci", "rc6_qt", "dtaci_s0"]:
        put(f"{pre}worst{nm.replace('_', '')}", pct(r["methods"][nm]["g6_cov"][gw], 1), prov + f" inclusion of {nm} in that state")
    for nm in ["qt", "aci", "rc6_qt", "dtaci_s0", "rc3_qt", "rc6_aci", "rollq", "split_conf"]:
        mm = r["methods"][nm]; a_ = r["cell"]["alpha"]
        put(f"{pre}{nm.replace('_', '')}short", pct(max(max(0.0, 1 - a_ - v) for v in mm["g6_cov"].values()), 2),
            prov + " largest shortfall below target over the six states, pp")
    for nm in ["qt", "aci", "rc6_qt"]:
        for g in range(6):
            put(f"{pre}st{nm.replace('_', '')}{g}", pct(r["methods"][nm]["g6_cov"][str(g)], 1), prov + f" inclusion of {nm} in state {g}")
        cv = [r["methods"][nm]["g6_cov"][str(g)] for g in range(6)]
        put(f"{pre}st{nm.replace('_', '')}min", pct(min(cv), 1), prov + f" lowest state inclusion of {nm}")
        put(f"{pre}st{nm.replace('_', '')}max", pct(max(cv), 1), prov + f" highest state inclusion of {nm}")
    sh = [r["methods"]["qt"]["g6_n"].get(str(g), 0) / r["methods"]["qt"]["n"] for g in range(6)]
    put(f"fig_{pre}_states_share", ",".join(f"{100 * x:.2f}" for x in sh), prov + " share of decisions per state")
    for g in range(6):
        put(f"{pre}stateshare{g}", pct(sh[g], 1 if sh[g] >= 0.01 else 2), prov + " share of test decisions in state, %")
    put(f"{pre}sharerisefull", pct(sum(sh[2:]), 1), prov + " share of test decisions in the rise and full states (2-5) together, %")
    wf = [r["methods"][f"dtaci_s{s_}"]["window_fail"] for s_ in range(5)]
    put(f"{pre}dtaciwfailmax", pct(max(wf), 3), prov + " largest share of failing 300-block windows over the 5 DtACI seeds, %")
    b = r["bound"]
    put(f"{pre}boundB", f"{b['B']:.2f}", prov + " max score over the run")
    put(f"{pre}boundeta", b["eta"], prov + " step size of RCQT used in the bound")
    sl_ = [v["realised"] - v["lower_bound"] for v in b["groups"].values() if v["lower_bound"] is not None and v["lower_bound"] > 0]
    put(f"{pre}boundviol", sum(1 for v in b["groups"].values() if v["lower_bound"] is not None and v["realised"] < v["lower_bound"]), prov + " states where realised < bound")
    put(f"{pre}boundslack", pct(max(sl_), 1), prov + " largest realised-minus-bound over states with a non-vacuous bound, pp")
    put(f"{pre}needfive", sep(int(round(b["B"] / (b["eta"] * 0.05), -2))), prov + " B/(eta*0.05): decisions a state needs for a 5 pp bound gap (rounded to 100)")
    put(f"{pre}zeroshare", pct(b["zero_label_share_test"], 1), prov + " share of zero labels in test")
    for g, v in b["groups"].items():
        lb = v["lower_bound"]
        put(f"{pre}bound{g}", pct(lb, 1) if lb is not None and lb > 0 else "vacuous", prov + f" Prop.1 lower bound state {g}, n={v['n']}")
        put(f"{pre}boundreal{g}", pct(v["realised"], 2), prov + f" realised inclusion state {g}")
        put(f"{pre}boundn{g}", sep(v["n"]), prov)
    # periods
    qc = r["methods"]["rc6_qt"]["quarter_cov"]
    put(f"{pre}nperiods", len(qc), prov + " number of periods (quarters on eth, 6-hour bins on base)")
    put(f"{pre}worstwin", pct(r["methods"]["rc6_qt"]["window_cov_p05"], 1), prov + " 5th percentile of 300-block window coverage, RCQT")
    put(f"{pre}worstwinqt", pct(r["methods"]["qt"]["window_cov_p05"], 1), prov + " 5th percentile of 300-block window coverage, QT")

    # pluggability
    for bp, raw in [("geth", "geth"), ("last", "last"), ("ema", "ema"), ("lqr", "lqr_raw"), ("gbm", "gbm_raw")]:
        qtn = "qt" if bp == "gbm" else f"qt@{bp}"; rcn = "rc6_qt" if bp == "gbm" else f"rc6_qt@{bp}"
        m = r["methods"]
        put(f"{pre}pl{bp}rawcov", pct(m[raw]["coverage"], 1), prov + f" raw {bp}")
        put(f"{pre}pl{bp}rawtip", fmt_tip(m[raw]["mean_tip"]), prov)
        for tag, nm in [("qt", qtn), ("rc", rcn)]:
            put(f"{pre}pl{bp}{tag}cov", pct(m[nm]["coverage"], 1), prov + f" {nm}")
            put(f"{pre}pl{bp}{tag}sgap", pct(m[nm]["g6_maxgap"], 1), prov + f" {nm}")
            put(f"{pre}pl{bp}{tag}tip", fmt_tip(m[nm]["mean_tip"]), prov + f" {nm}")
            put(f"{pre}pl{bp}{tag}tipm", f"{m[nm]['mean_tip'] * 1000:.3f}", prov + f" {nm} mean tip in 1e6 wei")

# ------------------------------------------------------------------ bootstrap
for ch, pre in [("eth", "e"), ("base", "b")]:
    f = ROOT / "results" / ch / "stats_primary.json"
    if not f.exists():
        continue
    s = json.loads(f.read_text())
    prov = f"results/{ch}/stats_primary.json ({s['B']} bootstrap resamples of {s['n_blocks_resampled']} {'days' if s['unit_seconds'] == 86400 else 'hours'}, Holm over 6 baselines)"
    for st, d in s["comparisons"].items():
        for o, v in d.items():
            k = f"{pre}bs{st.replace('_', '')}{o.replace('_', '')}"
            nd = 1 if st == "mean_tip" else 2
            put(k + "d", f"{v['delta']:+.{nd}f}", prov)
            put(k + "lo", f"{v['ci_lo']:+.{nd}f}", prov); put(k + "hi", f"{v['ci_hi']:+.{nd}f}", prov)
            pv = v["p_holm"]
            put(k + "p", "$<$0.002" if pv < 2.0 / s["B"] else f"{pv:.3f}", prov + " Holm-adjusted p (resolution 2/B)")
        mp = max(v["p_holm"] for v in d.values())
        put(f"{pre}bs{st.replace('_', '')}maxp", "$<$0.002" if mp < 2.0 / s["B"] else f"{mp:.3f}", prov + " largest Holm-adjusted p over the 6 comparisons")

# ------------------------------------------------------------------ grid over 18 settings x 2 chains
GRID = [(p, k, a) for p in [25, 50] for k in [1, 3, 10] for a in [0.2, 0.1, 0.05]]
summ = {}
for ch, pre in [("eth", "e"), ("base", "b")]:
    rows = [cells.get((ch, p, k, a)) for (p, k, a) in GRID]
    if any(x is None for x in rows):
        continue
    prov = f"results/{ch}/cell_*.json (18 settings, test split)"
    for nm in ["qt", "rc6_qt", "aci", "dtaci_s0", "split_conf", "geth", "rollq"]:
        gap = [abs(x["methods"][nm]["gap"]) for x in rows]
        sg = [x["methods"][nm]["g6_maxgap"] for x in rows]
        put(f"fig_{pre}_grid_gap_{nm.replace('_', '')}", ",".join(f"{100 * g:.3f}" for g in gap), prov + " |overall gap| pp per setting")
        put(f"fig_{pre}_grid_sgap_{nm.replace('_', '')}", ",".join(f"{100 * g:.3f}" for g in sg), prov + " max state gap pp per setting")
        summ[(ch, nm)] = (gap, sg)
    for nm in ["qt", "rc6_qt", "aci", "dtaci_s0"]:
        wg = [wgap1(x["methods"][nm], x["cell"]["alpha"]) for x in rows]
        put(f"fig_{pre}_grid_wgap_{nm.replace('_', '')}", ",".join(f"{100 * g:.3f}" for g in wg), prov + " weighted state gap pp")
        summ[(ch, nm, "w")] = wg
    nw = sum(a < b for a, b in zip(summ[(ch, "rc6_qt", "w")], summ[(ch, "qt", "w")]))
    put(f"{pre}gridwgapwins", nw, prov + " settings where RCQT weighted state gap < QT")
    put(f"{pre}gridwgapmedrc", f"{100 * np.median(summ[(ch, 'rc6_qt', 'w')]):.2f}", prov)
    put(f"{pre}gridwgapmedqt", f"{100 * np.median(summ[(ch, 'qt', 'w')]):.2f}", prov)
    tr = [x["methods"]["rc6_qt"]["mean_tip"] / x["methods"]["qt"]["mean_tip"] for x in rows]
    put(f"fig_{pre}_grid_tipratio", ",".join(f"{100 * (t - 1):.2f}" for t in tr), prov + " RCQT tip vs QT, %")
    put(f"{pre}gridmaxgaprc", f"{100 * max(summ[(ch, 'rc6_qt')][0]):.2f}", prov + " max |overall gap| of RCQT over 18 settings, pp")
    put(f"{pre}gridmaxgapqt", f"{100 * max(summ[(ch, 'qt')][0]):.2f}", prov)
    put(f"{pre}gridmaxgapaci", f"{100 * max(summ[(ch, 'aci')][0]):.2f}", prov)
    put(f"{pre}gridmaxgapdtaci", f"{100 * max(summ[(ch, 'dtaci_s0')][0]):.2f}", prov + " seed 0")
    put(f"{pre}gridmaxgapsplit", f"{100 * max(summ[(ch, 'split_conf')][0]):.1f}", prov)
    put(f"{pre}gridmaxgapgeth", f"{100 * max(summ[(ch, 'geth')][0]):.1f}", prov)
    nb = sum(a < b for a, b in zip(summ[(ch, 'rc6_qt')][1], summ[(ch, 'qt')][1]))
    put(f"{pre}gridsgapwins", nb, prov + " settings where RCQT max state gap < QT max state gap")
    put(f"{pre}gridsgapmedrc", f"{100 * np.median(summ[(ch, 'rc6_qt')][1]):.1f}", prov + " median max state gap RCQT")
    put(f"{pre}gridsgapmedqt", f"{100 * np.median(summ[(ch, 'qt')][1]):.1f}", prov + " median max state gap QT")
    put(f"{pre}gridtipmed", f"{100 * (np.median(tr) - 1):+.1f}", prov + " median tip change RCQT vs QT, %")
    put(f"{pre}gridtipmin", f"{100 * (min(tr) - 1):+.1f}", prov); put(f"{pre}gridtipmax", f"{100 * (max(tr) - 1):+.1f}", prov)

# ------------------------------------------------------------------ grid: one-sided shortfall and H1 bookkeeping
def shortfall(m, a):
    return max(max(0.0, 1 - a - v) for v in m["g6_cov"].values())


h1_exceed = []
for ch, pre in [("eth", "e"), ("base", "b")]:
    rows = [cells.get((ch, p, k, a)) for (p, k, a) in GRID]
    if any(x is None for x in rows):
        continue
    prov = f"results/{ch}/cell_*.json (18 settings, test split)"
    sf = {nm: [shortfall(x["methods"][nm], x["cell"]["alpha"]) for x in rows] for nm in ["qt", "rc6_qt", "aci", "dtaci_s0"]}
    for nm in sf:
        put(f"fig_{pre}_grid_short_{nm.replace('_', '')}", ",".join(f"{100 * g:.3f}" for g in sf[nm]), prov + " max state shortfall pp per setting")
    put(f"{pre}gridshortmaxrc", f"{100 * max(sf['rc6_qt']):.2f}", prov + " largest state shortfall of RCQT over 18 settings, pp")
    put(f"{pre}gridshortminqt", f"{100 * min(sf['qt']):.2f}", prov + " smallest state shortfall of QT over 18 settings, pp")
    put(f"{pre}gridshortmaxqt", f"{100 * max(sf['qt']):.2f}", prov + " largest state shortfall of QT over 18 settings, pp")
    put(f"{pre}gridshortwins", sum(a < b for a, b in zip(sf["rc6_qt"], sf["qt"])), prov + " settings where RCQT shortfall < QT shortfall")
    put(f"{pre}gridshortmedrc", f"{100 * np.median(sf['rc6_qt']):.2f}", prov); put(f"{pre}gridshortmedqt", f"{100 * np.median(sf['qt']):.2f}", prov)
    k1 = [i for i, (p_, k_, a_) in enumerate(GRID) if k_ == 1]; kn = [i for i in range(18) if i not in k1]
    put(f"{pre}gridshortmaxrckone", f"{100 * max(sf['rc6_qt'][i] for i in k1):.2f}", prov + " largest RCQT shortfall among k=1 settings")
    put(f"{pre}gridshortmaxrcklong", f"{100 * max(sf['rc6_qt'][i] for i in kn):.2f}", prov + " largest RCQT shortfall among k in {3,10}")
    put(f"{pre}gridshortmaxqtklong", f"{100 * max(sf['qt'][i] for i in kn):.2f}", prov + " largest QT shortfall among k in {3,10}")
    put(f"{pre}gridshortwinsklong", sum(sf["rc6_qt"][i] < sf["qt"][i] for i in kn), prov + " k in {3,10}: settings with RCQT shortfall < QT")
    mins = [min(x["methods"]["qt"]["g6_n"].values()) for x in rows]
    put(f"{pre}gridminstaten", sep(min(mins)), prov + " smallest number of test decisions in any state")
    put(f"{pre}gridmaxgapall", f"{100 * max(abs(x['methods'][nm]['gap']) for x in rows for nm in ['qt', 'rc6_qt', 'aci']):.2f}",
        prov + " largest |overall gap| of QT, RCQT, ACI over 18 settings")
    for (pk, x) in zip(GRID, rows):
        for nm in ["qt", "rc6_qt", "aci", "dtaci_s0"]:
            if abs(x["methods"][nm]["gap"]) > 0.01:
                h1_exceed.append((ch, pk, nm, abs(x["methods"][nm]["gap"])))
put("hone_nexceed", len(h1_exceed), "results/*/cell_*.json settings x online wrappers (QT, RCQT, ACI, DtACI seed 0) with |overall gap| > 1 pp: "
    + "; ".join(f"{c} p{p_} k{k_} a{a_} {nm} {100 * g:.2f}" for c, (p_, k_, a_), nm, g in h1_exceed))
put("hone_nexceed_dtaci", sum(1 for e in h1_exceed if e[2] == "dtaci_s0"), "of which DtACI")
put("hone_exceed_max", f"{100 * max([e[3] for e in h1_exceed] or [0]):.2f}", "largest such gap, pp")
put("hone_exceed_k", ",".join(sorted(set(str(e[1][1]) for e in h1_exceed))), "horizons k of these settings")

# ------------------------------------------------------------------ pre-specified hypotheses on the primary cell
for ch, pre in [("eth", "e"), ("base", "b")]:
    r = cells.get((ch, 25, 3, 0.1))
    if r is None:
        continue
    m = r["methods"]; prov = f"results/{ch}/cell_p25_k3_a0.1.json (H1-H3 of experiments/preregistration.md)"
    dt_gap = abs(np.mean([m[f"dtaci_s{s_}"]["coverage"] for s_ in range(5)]) - 0.9)
    put(f"{pre}honemaxgap", f"{100 * max([abs(m[nm]['gap']) for nm in ['qt', 'aci', 'rc6_qt']] + [dt_gap]):.2f}", prov + " H1: largest |overall gap| of the online wrappers")
    put(f"{pre}honerawq", f"{100 * max(m[nm]['max_quarter_gap'] for nm in ['geth', 'last', 'ema', 'const']):.1f}", prov + " H1: largest period gap of a raw heuristic")
    for o in ["qt", "aci"]:
        red_r = 1 - m["rc6_qt"]["regime_maxgap"] / m[o]["regime_maxgap"]
        red_s = 1 - m["rc6_qt"]["g6_maxgap"] / m[o]["g6_maxgap"]
        put(f"{pre}htworedr{o}", f"{100 * red_r:.0f}", prov + f" H2: relative reduction of the max 3-regime gap vs {o}, %")
        put(f"{pre}htworeds{o}", f"{100 * red_s:.0f}", prov + f" H2: relative reduction of the max 6-state gap vs {o}, %")
    bps = [("geth", "geth"), ("last", "last"), ("ema", "ema"), ("lqr", "lqr_raw"), ("gbm", "gbm_raw")]
    wr = [m["rc6_qt" if b == "gbm" else f"rc6_qt@{b}"] for b, _ in bps] + [m["qt" if b == "gbm" else f"qt@{b}"] for b, _ in bps]
    put(f"{pre}hthreemaxgap", f"{100 * max(abs(x['gap']) for x in wr):.2f}", prov + " H3: largest |overall gap| over 5 base predictors x {QT, RCQT}")
    raw_pin = np.array([m[rn]["pinball_log"] for _, rn in bps])
    tip_rc = np.array([m["rc6_qt" if b == "gbm" else f"rc6_qt@{b}"]["mean_tip"] for b, _ in bps])
    rk = lambda v: np.argsort(np.argsort(v))
    rho = 1 - 6 * np.sum((rk(raw_pin) - rk(tip_rc)) ** 2) / (5 * 24)
    put(f"{pre}hthreerho", f"{rho:.1f}", prov + " H3: Spearman rank correlation of raw log-pinball and RCQT mean tip over 5 base predictors")
    for b, rn in bps:
        put(f"{pre}plrawpin{b}", f"{m[rn]['pinball_log']:.3f}", prov + f" raw log-pinball of {b}")
    rcn = lambda b: "rc6_qt" if b == "gbm" else f"rc6_qt@{b}"
    qtn = lambda b: "qt" if b == "gbm" else f"qt@{b}"
    for b in ["geth", "last"]:
        put(f"{pre}plratio{b}", f"{m[rcn(b)]['mean_tip'] / m['rc6_qt']['mean_tip']:.1f}", prov + f" RCQT mean tip with base {b} / with GBM")
    good = [m[rcn(b)]["mean_tip"] for b in ["ema", "lqr", "gbm"]]
    put(f"{pre}plspreadgood", f"{100 * (max(good) / min(good) - 1):.1f}", prov + " spread of RCQT mean tips over EMA, linear QR, GBM bases, %")
    put(f"{pre}plrcwins", sum(m[rcn(b)]["g6_maxgap"] < m[qtn(b)]["g6_maxgap"] for b, _ in bps), prov + " base predictors where RCQT state gap < QT state gap (of 5)")

# ------------------------------------------------------------------ ablation, step size, reproduction (code/sensitivity.py)
for ch, pre in [("eth", "e"), ("base", "b")]:
    f = ROOT / "results" / ch / "sens_primary.json"
    if not f.exists():
        continue
    S = json.loads(f.read_text()); prov = f"results/{ch}/sens_primary.json (primary cell, test split)"
    for vn, v in S["variants"].items():
        t = v["by_eta"][str(v["selected_eta"])]["test"]
        put(f"{pre}ab{vn}eta", v["selected_eta"], prov + f" {vn}: dev-selected eta")
        put(f"{pre}ab{vn}sgap", pct(t["g6_maxgap"], 2), prov + f" {vn}: max state gap pp")
        put(f"{pre}ab{vn}short", pct(t["g6_short"], 2), prov + f" {vn}: max state shortfall pp")
        put(f"{pre}ab{vn}wgap", pct(t["g6_wgap"], 2), prov + f" {vn}: weighted state gap pp")
        put(f"{pre}ab{vn}rgap", pct(t["regime_maxgap"], 2), prov + f" {vn}: max base-fee-regime gap pp")
        put(f"{pre}ab{vn}spike", pct(t["spike_cov"]["1"], 1), prov + f" {vn}: inclusion in spike states")
        put(f"{pre}ab{vn}wfail", pct(t["window_fail"], 2), prov + f" {vn}: share of 300-block windows below target-10pp")
        put(f"{pre}ab{vn}tip", fmt_tip(t["mean_tip"]), prov + f" {vn}: mean tip gwei"); put(f"{pre}ab{vn}tipm", f"{t['mean_tip'] * 1000:.3f}", prov + " Mwei")
        for e, rr_ in v["by_eta"].items():
            t = rr_["test"]; ek = {"0.005": "a", "0.01": "b", "0.02": "c", "0.05": "d"}[e]
            put(f"{pre}eta{vn}{ek}sgap", pct(t["g6_maxgap"], 2), prov + f" {vn} eta={e}")
            put(f"{pre}eta{vn}{ek}short", pct(t["g6_short"], 2), prov + f" {vn} eta={e}")
            put(f"{pre}eta{vn}{ek}wfail", pct(t["window_fail"], 2), prov + f" {vn} eta={e} share of 300-block windows below target-10pp")
            put(f"{pre}eta{vn}{ek}tip", fmt_tip(t["mean_tip"]), prov + f" {vn} eta={e}"); put(f"{pre}eta{vn}{ek}tipm", f"{t['mean_tip'] * 1000:.3f}", prov)
            put(f"{pre}eta{vn}{ek}cov", pct(t["coverage"], 2), prov + f" {vn} eta={e}")
    sel_tips = [v["by_eta"][str(v["selected_eta"])]["test"]["mean_tip"] for v in S["variants"].values()]
    put(f"{pre}abtipspread", f"{100 * (max(sel_tips) / min(sel_tips) - 1):.1f}", prov + " spread of mean tips over the 4 state variants, %")
    tb = [S["variants"]["both"]["by_eta"][e]["test"]["mean_tip"] for e in ["0.005", "0.05"]]
    put(f"{pre}etatipspread", f"{100 * (tb[1] / tb[0] - 1):.1f}", prov + " RCQT mean tip at eta=0.05 relative to eta=0.005, %")
    rp = S["reproduction"]
    put(f"{pre}reprook", "yes" if all(x["cov_identical"] and x["max_rel_tip_diff"] == 0 for x in rp.values()) else "NO",
        prov + " reproduction of QT and RCQT per-block results: " + json.dumps(rp))

# ------------------------------------------------------------------ monthly series (eth primary)
fa = ROOT / "results" / "eth" / "arrays_p25_k3_a0.1.npz"
if fa.exists():
    a = np.load(fa)
    m = a["test"] & ~np.isnan(a["Y"])
    mon = pd.to_datetime(a["ts"][m], unit="s", utc=True).strftime("%Y-%m").values
    months = sorted(set(mon))
    put("fig_months", ",".join(str(i) for i in range(len(months))), "results/eth/arrays_p25_k3_a0.1.npz month index")
    put("fig_month_first", months[0], "month label"); put("fig_month_last", months[-1], "month label")
    for nm in ["geth", "const", "gbm_raw", "split_conf", "aci", "qt", "rc6_qt", "rollq", "last"]:
        cov = a["cov_" + nm][m]
        dfm = pd.DataFrame({"m": mon, "c": cov}).groupby("m")["c"].mean()
        put(f"fig_month_{nm.replace('_', '')}", ",".join(f"{100 * dfm[x]:.2f}" for x in months),
            "results/eth/arrays_p25_k3_a0.1.npz monthly inclusion rate, test")
        put(f"emonmin{nm.replace('_', '')}", pct(dfm.min(), 1), "monthly min"); put(f"emonmax{nm.replace('_', '')}", pct(dfm.max(), 1), "monthly max")
    put("enmonths", len(months), "number of test months (partial first/last included)")
    dmy = pd.DataFrame({"m": mon, "y": a["Y"][m]}).groupby("m")["y"]
    medy = dmy.median(); q90y = dmy.quantile(0.9)
    put("fig_month_medY", ",".join(f"{medy[x]:.6f}" for x in months), "monthly median label Y (gwei), test")
    put("fig_month_q90Y", ",".join(f"{q90y[x]:.6f}" for x in months), "monthly 90% quantile of Y (gwei), test")
    put("emedYmax", fmt_tip(medy.max()), "max monthly median label"); put("emedYmin", fmt_tip(medy.min()), "min monthly median label")
    put("eq90Ymax", fmt_tip(q90y.max()), "max monthly q90 label"); put("eq90Ymin", fmt_tip(q90y.min()), "min monthly q90 label")
    put("eq90Yratio", f"{q90y.max() / q90y.min():.0f}", "ratio max/min monthly q90 label")
    # case study: the 300 test decisions centred on the highest next-block base fee of the test split
    sys.path.insert(0, str(ROOT / "code")); import core as _c
    dd = np.load(ROOT / "data" / "eth_fees.npz")
    bmask = np.isin(dd["block"], a["block"][m])
    nb = dd["next_base"][bmask]
    i = int(np.argmax(nb)); lo = max(0, i - 150); hi = lo + 300
    blk = a["block"][m][lo:hi]
    put("case_block_first", sep(int(blk[0])), "case window first block"); put("case_block_last", sep(int(blk[-1])), "case window last block")
    tsc = a["ts"][m][lo]
    put("case_date", datetime.datetime.fromtimestamp(tsc, datetime.UTC).strftime("%Y-%m-%d %H:%M"), "case window start (UTC, interpolated)")
    put("case_maxbase", f"{nb[i]:.0f}", "highest next-block base fee in test (gwei)")
    put("fig_case_Y", ",".join(f"{x:.6f}" for x in a["Y"][m][lo:hi]), "labels in case window (gwei)")
    put("fig_case_qt", ",".join(f"{x:.6f}" for x in a["qt"][m][lo:hi]), "QT tips (gwei)")
    put("fig_case_rc", ",".join(f"{x:.6f}" for x in a["rc6_qt"][m][lo:hi]), "RCQT tips (gwei)")
    put("fig_case_state", ",".join(str(int(x)) for x in a["g6"][m][lo:hi]), "state ids in case window")
    for nm in ["qt", "rc6_qt"]:
        cv = a["cov_" + nm][m][lo:hi]
        put(f"case_cov_{nm.replace('_', '')}", pct(cv.mean(), 1), "inclusion rate in case window")
        put(f"case_tip_{nm.replace('_', '')}", fmt_tip(float(a[nm][m][lo:hi].mean())), "mean tip in case window")

# ------------------------------------------------------------------ geth check and timing
f = ROOT / "results" / "geth_check.json"
if f.exists():
    g = json.loads(f.read_text())
    rr = np.array([x["approx_gwei"] / x["exact_gwei"] for x in g if x["exact_gwei"]])
    put("gethchk_n", len(rr), "results/geth_check.json sample decision times")
    put("gethchk_eq", int(np.sum(np.abs(rr - 1) < 1e-9)), "results/geth_check.json samples where approximation == exact rule")
    put("gethchk_ge", int(np.sum(rr >= 1 - 1e-9)), "results/geth_check.json samples where approximation >= exact rule")
f = ROOT / "results" / "timing.json"
if f.exists():
    t = json.loads(f.read_text())
    put("time_n", sep(t["n_decisions"]), "results/timing.json number of timed decisions")
    for nm in ["rcqt", "aci", "dtaci", "gbm"]:
        put(f"time_{nm}_ns", f"{1000 * t[nm + '_us_per_decision']:.0f}" if t[nm + '_us_per_decision'] >= 0.01 else f"{1000 * t[nm + '_us_per_decision']:.1f}",
            f"results/timing.json ns per decision, {t['n_decisions']} decisions, single thread")
core.set_chain("base")
_X, _ref, _names = core.features(core.load("base"), 25)
put("n_features", len(_names), "code/core.py features(): " + " ".join(_names))
import os as _os
_tmp = OUT.with_suffix(".tex.tmp")      # atomic write: a killed run never leaves a truncated numbers.tex
_tmp.write_text("% Auto-generated by code/write_numbers.py on " + datetime.datetime.now(datetime.UTC).isoformat() +
                ". Do not edit by hand.\n" + "\n".join(L) + "\n")
_os.replace(_tmp, OUT)
print("wrote", len(L), "keys to", OUT)
