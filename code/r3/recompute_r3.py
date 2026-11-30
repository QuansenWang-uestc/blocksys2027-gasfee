#!/usr/bin/env python3
"""Independent recomputation of the numbers in manuscript/numbers.tex from the per-decision files (not from summary.json or
stats_lsm.json). Writes review/recompute_r3.tsv and prints a summary. Bootstrap intervals use a different seed (1) and are
compared with a tolerance of max(0.08, 10% of the interval width) points (Monte Carlo error of a 2.5% quantile is
larger when there are few day blocks, e.g. 11 in H2); all other values must match to the printed precision."""
import re, json, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "r3"
num = {}
for line in (ROOT / "manuscript" / "numbers.tex").read_text().splitlines():
    m = re.match(r"\\defres\{([^}]*)\}\{(.*)\}  %", line)
    if m:
        num[m.group(1)] = m.group(2)


def val(s):
    s = s.replace("$-$", "-").replace("{,}", "").replace("$<$", "<")
    return s


rows = []


def check(key, x, dec, tol=None):
    if key not in num:
        rows.append((key, "MISSING", "", f"{x}")); return
    s = val(num[key]).replace(",", "")
    if s.startswith("<"):
        ok = x <= float(s[1:]) + 1e-12
    else:
        tol_ = tol if tol is not None else 0.5 * 10 ** (-dec) + 1e-9
        ok = abs(float(s) - x) <= tol_
    rows.append((key, "ok" if ok else "FAIL", num[key], f"{x:.{dec + 2}f}"))


RUNS = {"J1": "confirm/H1/K10_a0.1_p5", "J2": "confirm/H1/K3_a0.1_p5", "J3": "confirm/H1/K10_a0.05_p5",
        "J4": "confirm/H2/K10_a0.1_p5", "J5": "confirm/H2/K3_a0.1_p5",
        "dA10": "dev2_A/K10_a0.1_p5", "dA3": "dev2_A/K3_a0.1_p5", "dB10": "dev2_B/K10_a0.1_p5", "dB3": "dev2_B/K3_a0.1_p5"}
rng = np.random.default_rng(1)
for tag, sub in RUNS.items():
    d = RES / sub
    if not (d / "lsm.npz").exists():
        continue
    Z = {p: np.load(d / f"{p}.npz") for p in ["immediate", "dip", "threshold", "lsm", "oracle"]}
    cost = {p: (z["base"] + z["tip"]).astype(np.float64) for p, z in Z.items()}
    ref = cost["immediate"].mean()
    for p in Z:
        check(f"{tag}_{p}_cost", cost[p].mean(), 4)
        if f"{tag}_{p}_costr" in num:
            check(f"{tag}_{p}_costr", cost[p].mean(), 2 if cost[p].mean() >= 1 else 3)
        check(f"{tag}_{p}_miss", 100 * Z[p]["miss"].mean(), 1)
        check(f"{tag}_{p}_sav", 100 * (1 - cost[p].mean() / ref), 2)
    if f"{tag}_dip_basesav" in num and num.get(f"{tag}_dip_tipinc") != "n/a":
        check(f"{tag}_dip_basesav", 100 * (1 - Z["dip"]["base"].mean() / Z["immediate"]["base"].mean()), 2)
        check(f"{tag}_dip_tipinc", 100 * (Z["dip"]["tip"].mean() / Z["immediate"]["tip"].mean() - 1), 0)
    so = 1 - cost["oracle"].mean() / ref
    for p in ["lsm", "threshold"]:
        check(f"{tag}_{p}_capture", 100 * (1 - cost[p].mean() / ref) / so, 0)
    blk = Z["lsm"]["block"]; day = (blk - blk[0]) // 7200; nd = int(day.max()) + 1
    sx = np.bincount(day, weights=cost["lsm"], minlength=nd)
    idx = rng.integers(0, nd, size=(2000, nd))
    for Y in ["immediate", "dip", "threshold"]:
        sy = np.bincount(day, weights=cost[Y], minlength=nd)
        check(f"{tag}_vs_{Y}_sav", 100 * (1 - sx.sum() / sy.sum()), 2)
        check(f"{tag}_vs_{Y}_daywin", 100 * (sx < sy).mean(), 0)
        bs = 100 * (1 - sx[idx].sum(1) / sy[idx].sum(1))
        lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)); tb = max(0.08, 0.1 * (hi - lo))
        check(f"{tag}_vs_{Y}_lo", lo, 2, tol=tb)
        check(f"{tag}_vs_{Y}_hi", hi, 2, tol=tb)
        if (bs > 0).all():
            check(f"{tag}_vs_{Y}_p", 0.0015, 3)
    check(f"{tag}_ndays", nd, 0)

# derived H1 / H2 descriptors
z = np.load(RES / "confirm/H1/K10_a0.1_p5/immediate.npz")
check("H1_n_dec_m", len(z["block"]) / 1e6, 2); check("H1_days", len(z["block"]) / 7200, 0)
check("base_share_pct", 100 * z["base"].mean() / (z["base"] + z["tip"]).mean(), 1)
z4 = np.load(RES / "confirm/H2/K10_a0.1_p5/immediate.npz")
check("H2_days", len(z4["block"]) / 7200, 1)
# step statistics (J1)
d = RES / "confirm/H1/K10_a0.1_p5"; imm = np.load(d / "immediate.npz")["base"]
for p, nm in [("threshold", "thr"), ("lsm", "lsm")]:
    z = np.load(d / f"{p}.npz"); j = z["jstar"].astype(int)
    check(f"J1_{nm}_lastshare", 100 * (j == 10).mean(), 1)
    check(f"J1_{nm}_firstshare", 100 * (j == 1).mean(), 1)
    check(f"J1_{nm}_lastbase", 100 * ((z["base"] / imm)[j == 10].mean() - 1), 1)
    check(f"J1_{nm}_lasttip_ratio", z["tip"][j == 10].mean() / z["tip"].mean(), 1)
# oscillation statistics, recomputed from the arrays
for key, arr, lo, hi in [("dev", "r3_eth_w.npz", None, None), ("H1", "r3_holdout_merge_w.npz", 16_320_000, 18_799_800)]:
    a = np.load(ROOT / "data" / arr); b = a["block"]; m = np.ones(len(b), bool)
    if lo:
        m &= (b >= lo) & (b < hi)
    lB = np.log(a["base_fee"][m].astype(float)); x = np.diff(lB); x -= x.mean()
    check(f"{key}_acf1", float(np.dot(x[:-1], x[1:]) / np.dot(x, x)), 2)
    n = len(lB) - 32
    W = np.stack([lB[1 + j: 1 + j + n] for j in range(10)], 1)
    check(f"{key}_oracle_base_K10", 100 * float((1 - np.exp(W.min(1) - W[:, 0])).mean()), 1)
# proxy validation values (from the JSON files written by validate_proxy.py; re-derived ranges)
for k in [1, 3, 10]:
    v = []
    for dday in ["2024-06-12", "2025-03-12", "2025-10-15", "2023-11-15"]:
        r = json.loads((RES / f"proxy_validation_{dday}_p5.json").read_text())
        v.append(100 * r[f"incl_k{k}"]["agree"])
    check(f"px_inck{k}_min", min(v), 1); check(f"px_inck{k}_max", max(v), 1)



def worst_miss(z, K):
    h = K - z["jstar"].astype(int) + 1; m = z["miss"].astype(float); w = 0.0
    for g in range(1, K + 1):
        sel = h == g
        if sel.mean() >= 0.01:
            w = max(w, m[sel].mean())
    return 100 * w


def tot(z):
    return (z["base"] + z["tip"]).astype(np.float64)


# ablations (development data), from the per-decision files
for W, frozen, shared, p25 in [("A", "dev2_A/K10_a0.1_p5", "abl_A/K10_a0.1_p5_shared", "abl_A/K10_a0.1_p25"),
                               ("B", "dev2_B/K10_a0.1_p5", "abl_B/K10_a0.1_p5_shared", "abl_B/K10_a0.1_p25")]:
    for var, sub in [("frozen", frozen), ("shared", shared), ("p25", p25)]:
        d = RES / sub; Z = {q: np.load(d / f"{q}.npz") for q in ["immediate", "threshold", "lsm"]}
        ci = tot(Z["immediate"]).mean(); cl = tot(Z["lsm"]).mean(); ct = tot(Z["threshold"]).mean()
        check(f"ab{W}_{var}_lsm_sav", 100 * (1 - cl / ci), 2)
        check(f"ab{W}_{var}_thr_sav", 100 * (1 - ct / ci), 2)
        check(f"ab{W}_{var}_lsm_vs_thr", 100 * (1 - cl / ct), 2)
        check(f"ab{W}_{var}_lsm_worstmiss", worst_miss(Z["lsm"], 10), 1)
        check(f"ab{W}_{var}_thr_worstmiss", worst_miss(Z["threshold"], 10), 1)

# J1 extras: worst horizon, ratio, absolute saving, base saving, step 9, 30-day bins
d = RES / "confirm/H1/K10_a0.1_p5"; Z = {q: np.load(d / f"{q}.npz") for q in ["immediate", "threshold", "lsm", "oracle"]}
check("J1_lsm_worstmiss", worst_miss(Z["lsm"], 10), 1)
ci, ct, cl = (tot(Z[q]).mean() for q in ["immediate", "threshold", "lsm"])
check("J1_lsm_vs_thr_ratio", (1 - cl / ci) / (1 - ct / ci), 1)
check("J1_abs_saving", ci - cl, 2)
check("J1_vs_immediate_basesav", 100 * (1 - Z["lsm"]["base"].sum() / Z["immediate"]["base"].sum()), 2)
check("J1_lsm_step9share", 100 * (Z["lsm"]["jstar"] == 9).mean(), 1)
blk = Z["immediate"]["block"]; bins = (blk - blk[0]) // 216_000; keep = np.bincount(bins) >= 100_000
cb = {q: np.bincount(bins, weights=tot(Z[q]))[keep] for q in Z}
sl = 100 * (1 - cb["lsm"] / cb["immediate"]); st = 100 * (1 - cb["threshold"] / cb["immediate"])
check("J1_bins_n", keep.sum(), 0); check("J1_bins_lsm_win", (cb["lsm"] < cb["threshold"]).sum(), 0)
check("J1_bins_lsm_min", sl.min(), 2); check("J1_bins_lsm_max", sl.max(), 2)
check("J1_bins_thr_min", st.min(), 2); check("J1_bins_thr_max", st.max(), 2)
S = json.loads((d / "summary.json").read_text())
hb_first = json.loads((RES / "holdout_build.json").read_text())["H1"]["first"]
check("J1_segsec_max", max(g["sec"] for g in S["segments"]), 0, tol=1)
check("H1_tipmult_h1", float(np.mean([np.exp(g["delta"][1] - g["delta"][10]) for g in S["segments"]])), 0, tol=0.5)
check("every_k", S["args"]["every"], 0); check("tr_k", S["args"]["tr"], 0)
check("eta", S["args"]["eta"], 2)
check("H1_warm_k", S["args"]["lo"] - hb_first, 0)
z4 = np.load(RES / "confirm/H2/K10_a0.1_p5/immediate.npz"); check("H2_n_dec_k", len(z4["block"]) / 1e3, 1)
# data ranges (transcription of the build records)
hb = json.loads((RES / "holdout_build.json").read_text())
check("H1_first", hb["H1"]["first"], 0); check("H1_last", hb["H1"]["last"], 0)
check("H2_first", hb["H2"]["tail_first"], 0); check("H2_last", hb["H2"]["last"], 0)
dv = np.load(ROOT / "data" / "r3_eth_w.npz")["block"]
check("dev_first", int(dv.min()), 0); check("dev_last", int(dv.max()), 0); check("dev_nblocks_m", len(dv) / 1e6, 2)
cc = json.loads((RES / "clip_check.json").read_text()); check("clip_H1_n", cc["H1"]["n_exceed"], 0)
# proxy validation: transcription of the validate_proxy.py outputs
for dday in ["2024-06-12", "2025-03-12", "2025-10-15", "2023-11-15"]:
    t = dday.replace("-", ""); r5 = json.loads((RES / f"proxy_validation_{dday}_p5.json").read_text())
    r25 = json.loads((RES / f"proxy_validation_{dday}_p25.json").read_text())
    check(f"px_{t}_ever", 100 * r5["share_ever_included"], 1)
    for k in [1, 3, 10]:
        check(f"px_{t}_p5_k{k}_agree", 100 * r5[f"k{k}"]["agree"], 1)
        check(f"px_{t}_p5_inck{k}_agree", 100 * r5[f"incl_k{k}"]["agree"], 1)
    check(f"px_{t}_p25_inck1_agree", 100 * r25["incl_k1"]["agree"], 1)
    check(f"px_{t}_p5_k3_rec", 100 * r5["k3"]["P(proxy|act)"], 1)
    nk = [k for k in r5 if k.startswith("n_tx")][0]; check(f"px_{t}_p5_n", r5[nk], 0)

# ================================================================== POST-HOC analyses: independent re-derivation
# from the per-decision files of every "ph" key used in the paper or the supplement (decimals inferred from the paper value).
def chk(key, x, tol=None):
    if key not in num:
        rows.append((key, "MISSING", "", f"{x}")); return
    s = val(num[key]).replace(",", "")
    dec = len(s.split(".")[1]) if "." in s else 0
    check(key, x, dec, tol)


def boot_ci(cx, cy, blk):
    day = (blk - blk[0]) // 7200; nd = int(day.max()) + 1
    sx = np.bincount(day, weights=cx, minlength=nd); sy = np.bincount(day, weights=cy, minlength=nd)
    idx = np.random.default_rng(1).integers(0, nd, size=(2000, nd))
    bs = 100 * (1 - sx[idx].sum(1) / sy[idx].sum(1)); lo, hi = np.quantile(bs, [0.025, 0.975])
    return 100 * (1 - sx.sum() / sy.sum()), lo, hi, max(0.08, 0.1 * (hi - lo)), 100 * (sx < sy).mean()


def ops_check(tag, d, names, wins=()):
    Z = {q: np.load(d / f"{q}.npz") for q in names}
    blk = Z["immediate"]["block"]; day = (blk - blk[0]) // 7200; nd = int(day.max()) + 1
    cnt = np.bincount(day, minlength=nd); full = cnt >= 3600
    b = Z["immediate"]["base"].astype(float)
    lvl = np.bincount(day, weights=b, minlength=nd) / np.maximum(cnt, 1)
    g = np.diff(np.log(b), prepend=np.log(b[0]))
    vol = np.sqrt(np.bincount(day, weights=g * g, minlength=nd) / np.maximum(cnt, 1))
    tl = full & (lvl >= np.quantile(lvl[full], 0.9)); tv = full & (vol >= np.quantile(vol[full], 0.9))
    pen = {}
    for q, z in Z.items():
        m = z["miss"].astype(float); c = tot(z)
        pen[q] = {pi: (c * (1 + pi * m)).mean() for pi in (1.0, 4.0)}
    for q, nm in [("immediate", "imm"), ("threshold", "thr"), ("lsm", "lsm")]:
        if q not in Z or f"ph{tag}_{nm}_dmax" not in num:
            continue
        m = Z[q]["miss"].astype(float); dm = (np.bincount(day, weights=m, minlength=nd) / np.maximum(cnt, 1))[full]
        for k_, x_ in [("dmax", dm.max()), ("dp99", np.quantile(dm, 0.99)), ("topL", m[tl[day]].mean()), ("topV", m[tv[day]].mean())]:
            if f"ph{tag}_{nm}_{k_}" in num:                       # the alpha-sweep runs only report dmax
                chk(f"ph{tag}_{nm}_{k_}", 100 * x_)
        chk(f"ph{tag}_{nm}_worsth", worst_miss(Z[q], 10))
        for w, lo_, hi_ in wins:
            sel = (blk >= lo_) & (blk < hi_); chk(f"ph{tag}_{nm}_{w}", 100 * m[sel].mean())
    for pi, pn in [(1.0, "1"), (4.0, "4")]:
        for Y, yn in [("immediate", "imm"), ("threshold", "thr")]:
            k = f"ph{tag}_lsm_pen{pn}_vs_{yn}"
            if k in num:
                chk(k, 100 * (1 - pen["lsm"][pi] / pen[Y][pi]))
    return Z


WINS = [("shapella", 17031270, 17038470), ("may2023", 17161588, 17382693)]
for tag, sub, w in [("J1", "confirm/H1/K10_a0.1_p5", WINS), ("J3", "confirm/H1/K10_a0.05_p5", WINS), ("J4", "confirm/H2/K10_a0.1_p5", ())]:
    Z = ops_check(tag, RES / sub, ["immediate", "threshold", "lsm"], w)
    h = 10 - Z["lsm"]["jstar"].astype(int) + 1; n = len(h)
    nmin = min((h == g).sum() for g in range(1, 11) if (h == g).mean() >= 0.01)
    chk(f"ph{tag}_lsm_minNh", round(nmin, -2), tol=0.5); chk(f"ph{tag}_lsm_boundpp", 100 * 2 * 12 / (0.05 * nmin))
# alpha sweep (frozen run_eval.py, other alpha)
for X, base in [("H1", "ph_H1"), ("H2", "ph_H2"), ("dA", "ph_dev_A"), ("dB", "ph_dev_B")]:
    for a, an in [("0.01", "01"), ("0.02", "02"), ("0.05", "05")]:
        d = RES / "posthoc" / base / f"K10_a{a}_p5"
        if not (d / "lsm.npz").exists():
            continue
        Z = ops_check(f"{X}a{an}", d, ["immediate", "dip", "threshold", "lsm"])
        c = {q: tot(z) for q, z in Z.items()}; ci = c["immediate"].mean()
        for q, nm in [("immediate", "imm"), ("dip", "dip"), ("threshold", "thr"), ("lsm", "lsm")]:
            if f"ph{X}a{an}_{nm}_sav" in num:
                chk(f"ph{X}a{an}_{nm}_sav", 100 * (1 - c[q].mean() / ci))
            if f"ph{X}a{an}_{nm}_miss" in num:
                chk(f"ph{X}a{an}_{nm}_miss", 100 * Z[q]["miss"].mean())
        chk(f"ph{X}a{an}_lsm_vs_thr", 100 * (1 - c["lsm"].mean() / c["threshold"].mean()))
        chk(f"ph{X}a{an}_lsm_dmax", 100 * (np.bincount((Z["lsm"]["block"] - Z["lsm"]["block"][0]) // 7200, weights=Z["lsm"]["miss"].astype(float))
                                            / np.bincount((Z["lsm"]["block"] - Z["lsm"]["block"][0]) // 7200))[np.bincount((Z["lsm"]["block"] - Z["lsm"]["block"][0]) // 7200) >= 3600].max())
        chk(f"ph{X}a{an}_lsm_worsth", worst_miss(Z["lsm"], 10))
        for Y, yn in [("immediate", "imm"), ("threshold", "thr")]:
            sv, lo, hi, tb, _ = boot_ci(c["lsm"], c[Y], Z["lsm"]["block"])
            chk(f"ph{X}a{an}_vs_{yn}_sav", sv)
            if f"ph{X}a{an}_vs_{yn}_lo" in num:
                chk(f"ph{X}a{an}_vs_{yn}_lo", lo, tol=tb); chk(f"ph{X}a{an}_vs_{yn}_hi", hi, tol=tb)
# extra baselines (run_eval_ext.py); Ebb = the matching pre-specified / development run
LSMDIR = {"H1": "confirm/H1/K10_a0.1_p5", "H2": "confirm/H2/K10_a0.1_p5", "dA": "dev2_A/K10_a0.1_p5", "dB": "dev2_B/K10_a0.1_p5"}
for X, base in [("H1", "ph_H1"), ("H2", "ph_H2"), ("dA", "ph_dev_A"), ("dB", "ph_dev_B")]:
    d = RES / "posthoc" / base / "K10_a0.1_p5_ext"; zl = np.load(RES / LSMDIR[X] / "lsm.npz"); cl = tot(zl)
    ci = tot(np.load(d / "immediate.npz")).mean(); v = []
    for q, nm in [("lsm_lin", "lsmlin"), ("gasrule", "gasrule"), ("gas_ema", "gasema"), ("thr_step", "thrstep"), ("forecast", "forecast")]:
        z = np.load(d / f"{q}.npz"); assert np.array_equal(z["block"], zl["block"]); cy = tot(z)
        if f"ph{X}_ext_{nm}_sav" in num:
            chk(f"ph{X}_ext_{nm}_sav", 100 * (1 - cy.mean() / ci))
        if f"ph{X}_ext_{nm}_miss" in num:
            chk(f"ph{X}_ext_{nm}_miss", 100 * z["miss"].mean())
        sv, lo, hi, tb, dw = boot_ci(cl, cy, zl["block"]); v.append(sv)
        chk(f"ph{X}_ext_{nm}_vs", sv); chk(f"ph{X}_ext_{nm}_daywin", dw)
        if f"ph{X}_ext_{nm}_lo" in num:
            chk(f"ph{X}_ext_{nm}_lo", lo, tol=tb); chk(f"ph{X}_ext_{nm}_hi", hi, tol=tb)
    chk(f"ph{X}_ext_minvs", min(v))
# absolute savings: own block->date mapping (Merge anchor + sampled headers, 12 s slots afterwards) and daily ETH/USDT closes
import datetime as _dt
_px = json.loads((ROOT / "data" / "eth_usd_daily.json").read_text())["close"]
_hd = np.array(json.loads((ROOT / "data" / "eth_headers.json").read_text())["headers"], dtype=np.int64)
_xb = np.r_[15_537_394, _hd[:, 0]]; _xt = np.r_[1_663_224_179, _hd[:, 1]]
for tag, sub, arr, lo_, hi_ in [("J1", "confirm/H1/K10_a0.1_p5", "r3_holdout_merge_w.npz", 16_320_000, 18_799_800),
                                ("J4", "confirm/H2/K10_a0.1_p5", "r3_holdout_tail_w.npz", 26_445_184, 26_517_800)]:
    d = RES / sub; Z = {q: np.load(d / f"{q}.npz") for q in ["immediate", "threshold", "lsm", "oracle"]}
    blk = Z["immediate"]["block"]; mid = (blk // 7200) * 7200 + 3600
    t = np.where(mid > _xb[-1], _xt[-1] + 12 * (mid - _xb[-1]), np.interp(mid, _xb, _xt))
    ud, inv = np.unique((t // 86400).astype(np.int64), return_inverse=True)
    pr = np.array([_px[_dt.datetime.fromtimestamp(int(x) * 86400, _dt.timezone.utc).strftime("%Y-%m-%d")] for x in ud])[inv]
    c = {q: tot(z) for q, z in Z.items()}
    chk(f"ph{tag}_gwei", (c["immediate"] - c["lsm"]).mean())
    chk(f"ph{tag}_usd_tx", ((c["immediate"] - c["lsm"]) * pr).mean() * 21_000e-9)
    chk(f"ph{tag}_usd_mgas", ((c["immediate"] - c["lsm"]) * pr).mean() * 1e-3)
    chk(f"ph{tag}_oracle_usd_mgas", ((c["immediate"] - c["oracle"]) * pr).mean() * 1e-3)
    chk(f"ph{tag}_usd_tx_thr", ((c["threshold"] - c["lsm"]) * pr).mean() * 21_000e-9)
    chk(f"ph{tag}_ethusd", pr.mean(), tol=0.5)
    chk(f"ph{tag}_tipshare", 100 * Z["immediate"]["tip"].mean() / c["immediate"].mean())
    dl = {q: np.where(Z[q]["incl"] < 0, 11, Z[q]["incl"]).astype(float).mean() for q in ["immediate", "lsm"]}
    chk(f"ph{tag}_delay_s", 12 * (dl["lsm"] - dl["immediate"]))
    A = np.load(ROOT / "data" / arr); m = (A["block"] >= lo_) & (A["block"] < hi_)
    chk(f"ph{tag}_r5zero", 100 * (A["R5w"][m] == 0).mean())
    # margin-adjusted miss rates: own implementation of the per-block success model with the measured inclusion rates
    pa = json.loads((d / "proxy_adjusted.json").read_text()); pm = json.loads((RES / "posthoc" / f"proxy_margin_{pa['day']}.json").read_text())
    ed = np.array([bb["lo"] for bb in pm["bins"]] + [pm["bins"][-1]["hi"]])
    ab = A["block"]; R5 = A["R5w"].astype(float)
    for q, nm in [("immediate", "imm"), ("threshold", "thr"), ("lsm", "lsm")]:
        z = Z[q]; s0 = np.searchsorted(ab, z["block"]); js = z["jstar"].astype(int); tip = np.rint(z["tip"] * 1e9)
        for cv in ["ever", "all"]:
            qq = np.array([bb[f"incl_next_{cv}"] for bb in pm["bins"]]); surv = np.ones(len(s0))
            for i in range(1, 11):
                Ri = R5[s0 + i]; hit = (js <= i) & (tip >= Ri)
                r = np.where(Ri > 0, tip / np.maximum(Ri, 1.0), 1e9)
                surv[hit] *= 1 - qq[np.clip(np.searchsorted(ed, r[hit], side="right") - 1, 0, len(qq) - 1)]
            chk(f"ph{tag}_{nm}_adj_{cv}", 100 * surv.mean())
        inc = z["incl"].astype(int); hit = inc > 0; Rb = R5[s0[hit] + inc[hit]]; rr = tip[hit] / np.maximum(Rb, 1.0)
        chk(f"ph{tag}_{nm}_margin", 100 * ((rr >= 1) & (rr < 1.1) & (Rb > 0)).mean())
# sender volumes and proxy-margin bins: transcription of posthoc_payoff.json / proxy_margin_*.json (Dumpster CSVs not re-read)
pay = json.loads((RES / "posthoc_payoff.json").read_text())
for tag in ["J1", "J4"]:
    chk(f"ph{tag}_rank10_tx", pay[tag]["rank10_transfers_per_day"])
    chk(f"ph{tag}_rank10_usd", pay[tag]["rank10_transfers_per_day"] * 365 * pay[tag]["lsm"]["usd_per_transfer"], tol=5)
    chk(f"ph{tag}_rank10_usd_thr", pay[tag]["rank10_transfers_per_day"] * 365 * pay[tag]["lsm"]["usd_per_transfer_vs_threshold"], tol=5)
mm = {"m_all": [], "m_ever": [], "b_all": [], "b_ever": []}
for dday in ["2024-06-12", "2025-03-12", "2025-10-15", "2023-11-15"]:
    r = json.loads((RES / "posthoc" / f"proxy_margin_{dday}.json").read_text()); t = dday.replace("-", "")
    for bi, bb in enumerate(r["bins"]):
        for cv in ["all", "ever"]:
            if f"ph_pm_{t}_bin{bi}_{cv}" in num and bb[f"incl_next_{cv}"] is not None:
                chk(f"ph_pm_{t}_bin{bi}_{cv}", 100 * bb[f"incl_next_{cv}"])
    mm["m_all"].append(100 * r["margin_1_1.1"]["incl_next_all"]); mm["m_ever"].append(100 * r["margin_1_1.1"]["incl_next_ever"])
    mm["b_all"].append(100 * r["below_0.9_1"]["incl_next_all"]); mm["b_ever"].append(100 * r["below_0.9_1"]["incl_next_ever"])
for k, v in mm.items():
    chk(f"ph_pm_{k}_min", min(v)); chk(f"ph_pm_{k}_max", max(v))

# ---- POST-HOC wallet-tip baseline, matched miss, margin detail: own implementation from arrays and per-decision files
from numpy.lib.stride_tricks import sliding_window_view as _swv
_ARR = {"dA": "r3_eth_w.npz", "dB": "r3_eth_w.npz", "H1": "r3_holdout_merge_w.npz", "H2": "r3_holdout_tail_w.npz"}
_RUN = {"dA": ("dev2_A/K10_a0.1_p5", "posthoc/ph_dev_A/K10_a0.01_p5"), "dB": ("dev2_B/K10_a0.1_p5", "posthoc/ph_dev_B/K10_a0.01_p5"),
        "H1": ("confirm/H1/K10_a0.1_p5", "posthoc/ph_H1/K10_a0.01_p5"), "H2": ("confirm/H2/K10_a0.1_p5", "posthoc/ph_H2/K10_a0.01_p5")}
_wmiss = []; _W = {}
for X in ["dA", "dB", "H1", "H2"]:
    A = np.load(ROOT / "data" / _ARR[X]); ab = A["block"]; bf = A["base_fee"].astype(float); R5 = A["R5w"].astype(float)
    E = np.load(RES / _RUN[X][0] / "lsm.npz"); I = np.load(RES / _RUN[X][0] / "immediate.npz"); S = np.load(RES / _RUN[X][1] / "lsm.npz")
    s0 = np.searchsorted(ab, E["block"]); assert np.array_equal(ab[s0], E["block"])
    ce = (E["base"] + E["tip"]).astype(float); cs = (S["base"] + S["tip"]).astype(float); ci = (I["base"] + I["tip"]).astype(float)
    chk(f"phW{X}_imm_tipshare", 100 * I["tip"].mean() / ci.mean()) if f"phW{X}_imm_tipshare" in num else None
    lo = s0.min() - 19
    for q in [25, 50, 75]:
        Rq = A[f"R{q}w"].astype(float)[lo:s0.max() + 1]
        tipw = np.ceil(np.median(_swv(Rq, 20), axis=1))[s0 - s0.min()]       # window k covers blocks lo+k..lo+k+19, i.e. t-19..t
        # first block t+i (i=1..10) whose R5 is at most the tip; miss pays base of t+11
        okm = np.stack([tipw >= R5[s0 + i] for i in range(1, 11)], 1)
        first = np.where(okm.any(1), okm.argmax(1) + 1, 11)
        cw = bf[s0 + first] + tipw / 1e9; miss = first == 11
        _wmiss.append(100 * miss.mean()); kq = f"phW{X}_p{q}"
        if X == "H1" and q == 50:
            _W["cw"] = cw; _W["ce"] = ce; _W["cs"] = cs; _W["ci"] = ci
        chk(kq + "_cost", cw.mean()); chk(kq + "_miss", 100 * miss.mean()); chk(kq + "_tipshare", 100 * (tipw / 1e9).mean() / cw.mean())
        sv, l, h, tol, dw = boot_ci(ce, cw, E["block"]); chk(kq + "_vs", sv); chk(kq + "_lo", l, tol); chk(kq + "_hi", h, tol); chk(kq + "_daywin", dw)
        chk(kq + "_immvs", 100 * (1 - ci.sum() / cw.sum()))
        sv, l, h, tol, dw = boot_ci(cs, cw, E["block"]); chk(kq + "_svs", sv); chk(kq + "_slo", l, tol); chk(kq + "_shi", h, tol)
chk("phW_maxmiss", max(_wmiss))
_A1 = np.load(ROOT / "data" / "r3_holdout_merge_w.npz"); _ab = _A1["block"]; _bf = _A1["base_fee"].astype(float)
_E1 = np.load(RES / "confirm/H1/K10_a0.1_p5/lsm.npz"); _s1 = np.searchsorted(_ab, _E1["block"])
_Rm = _A1["R50w"].astype(float)[_s1.min() - 19:_s1.max() + 1]; _tw = np.ceil(np.median(_swv(_Rm, 20), axis=1))[_s1 - _s1.min()] / 1e9
chk("phWH1_p50_baseshare", 100 * (1 - _tw.mean() / _W["cw"].mean()))
chk("phWH1_p50_gwei", _W["cw"].mean() - _W["ce"].mean()); chk("phWH1_p50_gwei_strict", _W["cw"].mean() - _W["cs"].mean())
chk("phWH1_p50_gwei_ratio", (_W["cw"].mean() - _W["ce"].mean()) / (_W["ci"].mean() - _W["ce"].mean()))
# matched miss: Ebb at alpha 0.05 (J3) vs immediate at alpha 0.1 (J1)
_a = np.load(RES / "confirm/H1/K10_a0.05_p5/lsm.npz"); _b = np.load(RES / "confirm/H1/K10_a0.1_p5/immediate.npz")
chk("phM_sav", 100 * (1 - (_a["base"] + _a["tip"]).mean() / (_b["base"] + _b["tip"]).mean()))
for k1, k2 in [("phM_ebb_adj_ever", "phJ3_lsm_adj_ever"), ("phM_ebb_adj_all", "phJ3_lsm_adj_all"), ("phM_imm_adj_ever", "phJ1_imm_adj_ever"), ("phM_imm_adj_all", "phJ1_imm_adj_all")]:
    rows.append((k1, "ok" if num[k1] == num[k2] else "FAIL", num[k1], num[k2]))
# margin-adjusted misses for J3 and H1 alpha 0.01, margin split by horizon, wallet adjusted miss
_pm = json.loads((RES / "posthoc" / "proxy_margin_2023-11-15.json").read_text()); _ed = np.array([bb["lo"] for bb in _pm["bins"]] + [_pm["bins"][-1]["hi"]])
_R5 = _A1["R5w"].astype(float); _gu = _A1["gas_used"].astype(float)
def _adj(s0, js, tip, cv):
    qq = np.array([bb[f"incl_next_{cv}"] for bb in _pm["bins"]]); surv = np.ones(len(s0))
    for i in range(1, 11):
        Ri = _R5[s0 + i]; hit = (js <= i) & (tip >= Ri); r = np.where(Ri > 0, tip / np.maximum(Ri, 1.0), 1e9)
        surv[hit] *= 1 - qq[np.clip(np.searchsorted(_ed, r[hit], side="right") - 1, 0, len(qq) - 1)]
    return 100 * surv.mean()
for tag, sub in [("J3", "confirm/H1/K10_a0.05_p5"), ("H1a01", "posthoc/ph_H1/K10_a0.01_p5"), ("MDH1", "confirm/H1/K10_a0.1_p5"), ("MDH1a01", "posthoc/ph_H1/K10_a0.01_p5")]:
    for q, nm in [("immediate", "imm"), ("threshold", "thr"), ("lsm", "lsm")]:
        z = np.load(RES / sub / f"{q}.npz"); s0 = np.searchsorted(_ab, z["block"]); js = z["jstar"].astype(int); tip = np.rint(z["tip"] * 1e9)
        inc = z["incl"].astype(int); hit = inc > 0; Rb = _R5[s0[hit] + inc[hit]]; rr = tip[hit] / np.maximum(Rb, 1.0); mg = (rr >= 1) & (rr < 1.1) & (Rb > 0)
        if not tag.startswith("MD"):
            for cv in ["ever", "all"]:
                chk(f"ph{tag}_{nm}_adj_{cv}", _adj(s0, js, tip, cv))
            chk(f"ph{tag}_{nm}_margin", 100 * mg.mean())
        else:
            chk(f"ph{tag}_{nm}_margin", 100 * mg.mean()); h = 11 - js[hit]
            for hn, msk in [("hK", h == 10), ("hmid", (h >= 2) & (h < 10)), ("h1", h == 1)]:
                chk(f"ph{tag}_{nm}_{hn}_share", 100 * msk.mean())
                if msk.any():
                    chk(f"ph{tag}_{nm}_{hn}_margin", 100 * mg[msk].mean())
            chk(f"ph{tag}_{nm}_gasprev", _gu[s0[hit] + js[hit] - 1].mean())
_cw = np.ceil(np.median(_swv(_A1["R50w"].astype(float)[_s1.min() - 19:_s1.max() + 1], 20), axis=1))[_s1 - _s1.min()]
for cv in ["ever", "all"]:
    chk(f"phMDH1_wal_adj_{cv}", _adj(_s1, np.ones(len(_s1), int), _cw, cv))
# Prop. 1 slack keys and subset maximum
chk("bound_N_1pp", 2 * 12 / (0.05 * 0.01)); chk("bound_pp_wallet", 100 * 2 * 12 / (0.05 * 1000))
_ops = json.loads((RES / "confirm/H1/K10_a0.1_p5/posthoc_ops.json").read_text())["policies"]["lsm"]
chk("phJ1_lsm_subsetmax", 100 * max(_ops[k] for k in ["miss_topdecile_level", "miss_topdecile_vol", "miss_shapella", "miss_may2023"]))
import inspect, sys as _s
_s.path.insert(0, str(ROOT / "code" / "r3")); import sim as _sim  # noqa: E402
check("cap", inspect.signature(_sim.simulate).parameters["cap"].default, 0)

out = ROOT / "review" / "recompute_r3.tsv"
out.write_text("key\tstatus\tpaper\trecomputed\n" + "\n".join("\t".join(map(str, r)) for r in rows) + "\n")
nf = sum(r[1] != "ok" for r in rows)
print(f"recompute_r3: {len(rows)} checks, {nf} not ok -> {out}")
for r in rows:
    if r[1] != "ok":
        print("  ", r)
