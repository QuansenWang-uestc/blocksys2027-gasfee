#!/usr/bin/env python3
"""Round 3: the single source of numbers. Reads result files only; writes manuscript/numbers.tex atomically.
Every key: \\defres{key}{value}  % provenance. Derived values (differences, ratios) are computed here."""
import json, os, datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "r3"
OUT = ROOT / "manuscript" / "numbers.tex"
K = {}


def put(key, val, prov):
    K[key] = (val, prov)


def f(x, d=2):
    return f"{x:.{d}f}".replace("-", "$-$")


def sgn(x, d=2):
    return f"{x:+.{d}f}".replace("+", "+").replace("-", "$-$")


def thou(n):
    return f"{int(n):,}".replace(",", "{,}")


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------ fixed design constants (from the frozen config)
put("eta", "0.05", "run_eval.py default --eta (frozen, preregistration_r3.md)")
put("cap", "12", "sim.simulate cap (frozen)")
put("every_k", "250{,}000", "run_eval.py --every (frozen)")
put("tr_k", "750{,}000", "run_eval.py --tr (frozen)")
put("alpha_main", "0.1", "preregistration_r3.md J1")

# ------------------------------------------------------------------ data ranges
put("dev_first", thou(18_800_000), "data/eth_fees_meta.json")
put("dev_last", thou(26_445_183), "data/eth_fees_meta.json")
put("dev_nblocks_m", "7.65", "data/eth_fees_meta.json n_blocks=7,645,184")

hb = load(RES / "holdout_build.json")
if hb:
    h1, h2 = hb["H1"], hb["H2"]
    put("H1_first", thou(h1["first"]), "results/r3/holdout_build.json")
    put("H1_last", thou(h1["last"]), "results/r3/holdout_build.json")
    put("H2_first", thou(h2["tail_first"]), "results/r3/holdout_build.json")
    put("H2_last", thou(h2["last"]), "results/r3/holdout_build.json")

# ------------------------------------------------------------------ oscillation (dev, H1)
osc = load(RES / "dev_oscillation.json")
if osc:
    put("dev_acf1", sgn(osc["acf"]["1"]), "results/r3/dev_oscillation.json acf lag 1, all dev blocks")
    for k in [3, 10, 25]:
        put(f"dev_oracle_base_K{k}", f(osc["oracle_base_saving_pct"][str(k)], 1), "results/r3/dev_oscillation.json (hindsight base fee, %)")
osc1 = load(RES / "H1_oscillation.json")
if osc1:
    put("H1_acf1", sgn(osc1["acf"]["1"]), "results/r3/H1_oscillation.json acf lag 1, H1 evaluation blocks")
    for k in [3, 10, 25]:
        put(f"H1_oracle_base_K{k}", f(osc1["oracle_base_saving_pct"][str(k)], 1), "results/r3/H1_oscillation.json")

# ------------------------------------------------------------------ proxy validation
for day in ["2024-06-12", "2025-03-12", "2025-10-15", "2023-11-15"]:
    for pct in [5, 25]:
        r = load(RES / f"proxy_validation_{day}_p{pct}.json")
        if not r:
            continue
        tag = day.replace("-", "")
        put(f"px_{tag}_p{pct}_n", thou(r["n_tx_type2"]), f"results/r3/proxy_validation_{day}_p{pct}.json")
        if "share_ever_included" in r:
            put(f"px_{tag}_ever", f(100 * r["share_ever_included"], 1), f"proxy_validation_{day}_p{pct}.json share_ever_included")
            for k in [1, 3, 10]:
                y = r[f"incl_k{k}"]
                put(f"px_{tag}_p{pct}_inck{k}_agree", f(100 * y["agree"], 1), "agreement among transactions included at some point")
                put(f"px_{tag}_p{pct}_inck{k}_prec", f(100 * y["P(act|proxy)"], 1), "precision among transactions included at some point")
        for k in [1, 3, 10]:
            x = r[f"k{k}"]
            put(f"px_{tag}_p{pct}_k{k}_agree", f(100 * x["agree"], 1), f"proxy_validation_{day}_p{pct}.json agree")
            put(f"px_{tag}_p{pct}_k{k}_prec", f(100 * x["P(act|proxy)"], 1), "P(included | proxy)")
            put(f"px_{tag}_p{pct}_k{k}_rec", f(100 * x["P(proxy|act)"], 1), "P(proxy | included)")

for k in [1, 3, 10]:
    vals = [float(K[f"px_{d}_p5_inck{k}_agree"][0]) for d in ["20240612", "20250312", "20251015", "20231115"] if f"px_{d}_p5_inck{k}_agree" in K]
    if vals:
        put(f"px_inck{k}_min", f(min(vals), 1), f"min over validation days of px_*_p5_inck{k}_agree (n_days={len(vals)})")
        put(f"px_inck{k}_max", f(max(vals), 1), f"max over validation days of px_*_p5_inck{k}_agree (n_days={len(vals)})")

# ------------------------------------------------------------------ development runs (dev2) and confirmatory runs
POL = ["immediate", "dip", "threshold", "lsm", "oracle"]


def run_block(tag, d, prov):
    s = load(d / "summary.json"); st = load(d / "stats_lsm.json")
    if not s:
        return
    P = s["policies"]; ref = P["immediate"]["cost_mean"]
    for p in POL:
        put(f"{tag}_{p}_cost", f(P[p]["cost_mean"], 4), f"{prov}/summary.json cost_mean (gwei per gas)")
        put(f"{tag}_{p}_miss", f(100 * P[p]["miss"], 1), f"{prov}/summary.json miss (%)")
        put(f"{tag}_{p}_sav", f(100 * (1 - P[p]["cost_mean"] / ref), 2), f"{prov}: 1 - cost/cost_immediate (%)")
        put(f"{tag}_{p}_delay", f(P[p]["delay_mean"], 2), f"{prov}/summary.json delay_mean (blocks)")
        put(f"{tag}_{p}_tip", f(P[p]["tip_mean"], 4), f"{prov}/summary.json tip_mean")
        put(f"{tag}_{p}_base", f(P[p]["base_mean"], 4), f"{prov}/summary.json base_mean")
        cm = P[p]["cost_mean"]
        put(f"{tag}_{p}_costr", f(cm, 2) if cm >= 1 else f(cm, 3), f"{prov}/summary.json cost_mean, rounded for tables")
        if p == "dip" and "immediate" in P:
            put(f"{tag}_dip_basesav", f(100 * (1 - P["dip"]["base_mean"] / P["immediate"]["base_mean"]), 2), f"{prov}: dip base-fee saving vs immediate (%)")
            put(f"{tag}_dip_tipinc", f(100 * (P["dip"]["tip_mean"] / P["immediate"]["tip_mean"] - 1), 0) if P["immediate"]["tip_mean"] > 0 else "n/a", f"{prov}: dip mean tip vs immediate (% increase)")
    put(f"{tag}_base_share", f(100 * P["immediate"]["base_mean"] / P["immediate"]["cost_mean"], 1), f"{prov}: immediate base/cost")
    so = 1 - P["oracle"]["cost_mean"] / ref
    for p in ["lsm", "threshold", "dip"]:
        put(f"{tag}_{p}_capture", f(100 * (1 - P[p]["cost_mean"] / ref) / so, 0), f"{prov}: saving(p)/saving(oracle) (%)")
    put(f"{tag}_lsm_vs_thr_ratio", f((1 - P["lsm"]["cost_mean"] / ref) / max(1e-12, 1 - P["threshold"]["cost_mean"] / ref), 1),
        f"{prov}: saving(lsm)/saving(threshold)")
    if st:
        for Y, v in st["comparisons"].items():
            put(f"{tag}_vs_{Y}_sav", f(v["saving_pct"], 2), f"{prov}/stats_lsm.json saving_pct")
            put(f"{tag}_vs_{Y}_lo", f(v["ci95_pct"][0], 2), f"{prov}/stats_lsm.json ci95 lower")
            put(f"{tag}_vs_{Y}_hi", f(v["ci95_pct"][1], 2), f"{prov}/stats_lsm.json ci95 upper")
            put(f"{tag}_vs_{Y}_p", ("$<$0.002" if v["p_boot"] <= 1 / 2000 + 1e-12 else f(v["p_holm"], 3)), f"{prov}/stats_lsm.json p_holm (bootstrap resolution 3/2000 after Holm)")
            put(f"{tag}_vs_{Y}_basesav", f(v["base_saving_pct"], 2), f"{prov}/stats_lsm.json base_saving_pct")
            if np.isfinite(v["tip_change_pct"]):
                put(f"{tag}_vs_{Y}_tipchg", sgn(v["tip_change_pct"], 0), f"{prov}/stats_lsm.json tip_change_pct")
            put(f"{tag}_vs_{Y}_daywin", f(100 * v["day_win_share"], 0), f"{prov}/stats_lsm.json day_win_share (%)")
        put(f"{tag}_ndays", str(st["n_days"]), f"{prov}/stats_lsm.json n_days")
        put(f"{tag}_ndec", thou(st["n_decisions"]), f"{prov}/stats_lsm.json n_decisions")
    segs = s["segments"]
    put(f"{tag}_nseg", str(len(segs)), f"{prov}/summary.json segments")
    put(f"{tag}_segsec_max", f(max(x["sec"] for x in segs), 0), f"{prov}/summary.json max seconds per segment (all policies)")
    dl = np.array([x["delta"] for x in segs])
    Kk = dl.shape[1] - 1
    put(f"{tag}_tipmult_h1", f(float(np.mean(np.exp(dl[:, 1] - dl[:, Kk]))), 0), f"{prov}: mean over segments of exp(delta_1 - delta_K)")


for tag, sub in [("dA10", "dev2_A/K10_a0.1_p5"), ("dA3", "dev2_A/K3_a0.1_p5"), ("dB10", "dev2_B/K10_a0.1_p5"), ("dB3", "dev2_B/K3_a0.1_p5")]:
    run_block(tag, RES / sub, f"results/r3/{sub}")
for tag, sub in [("J1", "confirm/H1/K10_a0.1_p5"), ("J2", "confirm/H1/K3_a0.1_p5"), ("J3", "confirm/H1/K10_a0.05_p5"),
                 ("J4", "confirm/H2/K10_a0.1_p5"), ("J5", "confirm/H2/K3_a0.1_p5")]:
    run_block(tag, RES / sub, f"results/r3/{sub}")

# ------------------------------------------------------------------ ablations on development data (K=10, alpha 0.1)
for W, dd, ab in [("A", "dev2_A", "abl_A"), ("B", "dev2_B", "abl_B")]:
    for var, sub in [("frozen", f"{dd}/K10_a0.1_p5"), ("shared", f"{ab}/K10_a0.1_p5_shared"), ("p25", f"{ab}/K10_a0.1_p25")]:
        sm = load(RES / sub / "summary.json")
        if not sm:
            continue
        P = sm["policies"]; ref = P["immediate"]["cost_mean"]
        put(f"ab{W}_{var}_lsm_sav", f(100 * (1 - P["lsm"]["cost_mean"] / ref), 2), f"results/r3/{sub}/summary.json")
        put(f"ab{W}_{var}_thr_sav", f(100 * (1 - P["threshold"]["cost_mean"] / ref), 2), f"results/r3/{sub}/summary.json")
        put(f"ab{W}_{var}_lsm_vs_thr", f(100 * (1 - P["lsm"]["cost_mean"] / P["threshold"]["cost_mean"]), 2), f"results/r3/{sub}: 1 - lsm/threshold")
        hm = load(RES / sub / "horizon_miss.json")
        if hm:
            put(f"ab{W}_{var}_lsm_worstmiss", f(100 * hm["lsm"]["worst_miss_h_share>=1%"], 1), f"results/r3/{sub}/horizon_miss.json (horizons with >=1% of decisions)")
            put(f"ab{W}_{var}_thr_worstmiss", f(100 * hm["threshold"]["worst_miss_h_share>=1%"], 1), f"results/r3/{sub}/horizon_miss.json")
for tag, sub in [("J1", "confirm/H1/K10_a0.1_p5"), ("J4", "confirm/H2/K10_a0.1_p5")]:
    hm = load(RES / sub / "horizon_miss.json")
    if hm:
        put(f"{tag}_lsm_worstmiss", f(100 * hm["lsm"]["worst_miss_h_share>=1%"], 1), f"results/r3/{sub}/horizon_miss.json")
        for pp, nm in [("lsm", "lsm"), ("threshold", "thr"), ("oracle", "oracle")]:
            put(f"{tag}_{nm}_shareh2", f(100 * hm[pp]["share_h<=2"], 1), f"results/r3/{sub}/horizon_miss.json share of decisions broadcast with <=2 blocks left (%)")

ss = load(RES / "confirm/H1/K10_a0.1_p5/step_stats.json")
if ss:
    pv = "results/r3/confirm/H1/K10_a0.1_p5/step_stats.json"
    for pp, nm in [("threshold", "thr"), ("lsm", "lsm")]:
        put(f"J1_{nm}_lastshare", f(100 * ss[pp]["share"][-1], 1), f"{pv} share broadcast at step K (%)")
        put(f"J1_{nm}_lasttip_ratio", f(ss[pp]["tip"][-1] / ss[pp]["tip_mean"], 1), f"{pv} mean tip at step K / mean tip")
        put(f"J1_{nm}_lastbase", f(100 * (ss[pp]["base_ratio"][-1] - 1), 1), f"{pv} base fee at step K vs immediate (%)")
        put(f"J1_{nm}_firstshare", f(100 * ss[pp]["share"][0], 1), f"{pv} share broadcast at step 1 (%)")
    put("J1_lsm_step9share", f(100 * ss["lsm"]["share"][-2], 1), f"{pv} lsm share at step K-1 (%)")

bs = load(RES / "confirm/H1/K10_a0.1_p5/bin_stats.json")
if bs:
    pv = "results/r3/confirm/H1/K10_a0.1_p5/bin_stats.json"
    put("J1_bins_n", str(bs["n_bins"]), pv); put("J1_bins_lsm_win", str(bs["bins_lsm_gt_thr"]), pv)
    put("J1_bins_lsm_min", f(min(bs["saving_pct"]["lsm"]), 2), pv + " min over bins"); put("J1_bins_lsm_max", f(max(bs["saving_pct"]["lsm"]), 2), pv)
    put("J1_bins_thr_min", sgn(min(bs["saving_pct"]["threshold"]), 2), pv + " min over bins"); put("J1_bins_thr_max", f(max(bs["saving_pct"]["threshold"]), 2), pv)

if "J1_immediate_cost" in K and "J1_lsm_cost" in K:
    put("J1_abs_saving", f(float(K["J1_immediate_cost"][0]) - float(K["J1_lsm_cost"][0]), 2), "J1 immediate cost - lsm cost (gwei per gas)")

if "J1_base_share" in K:
    put("base_share_pct", K["J1_base_share"][0], "= J1_base_share")
if "J1_tipmult_h1" in K:
    put("H1_tipmult_h1", K["J1_tipmult_h1"][0], "= J1_tipmult_h1")
if "J1_ndec" in K:
    n = int(K["J1_ndec"][0].replace("{,}", ""))
    put("H1_n_dec_m", f(n / 1e6, 2), "J1 n_decisions / 1e6")
    put("H1_days", f(n / 7200, 0), "J1 n_decisions / 7200 blocks per day")
    put("H1_warm_k", thou(16_320_000 - 15_537_394), "preregistration_r3.md: 16,320,000 - 15,537,394")
if "J4_ndec" in K:
    n = int(K["J4_ndec"][0].replace("{,}", ""))
    put("H2_n_dec_k", f(n / 1e3, 1), "J4 n_decisions / 1e3")
    put("H2_days", f(n / 7200, 1), "J4 n_decisions / 7200 blocks per day")

# ------------------------------------------------------------------ Proposition 1 assumption check (clip_check.py)
_cc = RES / "clip_check.json"
if _cc.exists():
    _c = json.loads(_cc.read_text())
    put("clip_H1_n", str(_c["H1"]["n_exceed"]), "POST-HOC results/r3/clip_check.json H1 n_exceed")
    put("clip_H2_n", str(_c["H2"]["n_exceed"]), "POST-HOC results/r3/clip_check.json H2 n_exceed")
# ================================================================== POST-HOC analyses (run after the confirmatory test), keys prefixed "ph"
PH = "POST-HOC "
pay = load(RES / "posthoc_payoff.json")
if pay:
    pv = PH + "results/r3/posthoc_payoff.json"
    for tag, dg, du in [("J1", 2, 3), ("J4", 3, 4)]:
        r = pay[tag]
        put(f"ph{tag}_gwei", f(r["lsm"]["gwei_per_gas"], dg), pv + f" {tag} Ebb saving vs immediate, gwei per gas")
        put(f"ph{tag}_gwei_thr", f(r["lsm"]["gwei_per_gas"] - r["threshold"]["gwei_per_gas"], dg), pv + f" {tag} Ebb - threshold, gwei per gas")
        put(f"ph{tag}_usd_tx", f(r["lsm"]["usd_per_transfer"], du), pv + f" {tag} USD per 21,000-gas transfer vs immediate")
        put(f"ph{tag}_usd_tx_thr", f(r["lsm"]["usd_per_transfer_vs_threshold"], du), pv + f" {tag} USD per transfer vs threshold")
        put(f"ph{tag}_usd_mgas", f(r["lsm"]["usd_per_mgas"], 2 if tag == "J1" else 3), pv + f" {tag} USD per 1M gas vs immediate")
        put(f"ph{tag}_oracle_usd_mgas", f(r["oracle"]["usd_per_mgas"], 2 if tag == "J1" else 3), pv + f" {tag} oracle USD per 1M gas")
        put(f"ph{tag}_ethusd", thou(round(r["eth_usd_mean"])), pv + f" {tag} mean daily ETH/USDT close over the decision days")
        put(f"ph{tag}_delay_s", f(r["extra_delay_s_lsm"], 0), pv + f" {tag} extra mean time to inclusion of Ebb vs immediate (12 s blocks)")
        put(f"ph{tag}_rank10_tx", thou(r["rank10_transfers_per_day"]), pv + f" plain transfers per day of the 10th-largest sender (Dumpster)")
        put(f"ph{tag}_rank10_usd", thou(round(r["rank10_usd_per_year_vs_imm"], -1)), pv + f" {tag} USD per year for that sender vs immediate")
        put(f"ph{tag}_rank10_usd_thr", thou(round(r["rank10_usd_per_year_vs_thr"], -1)), pv + f" {tag} USD per year vs threshold")
        put(f"ph{tag}_tipshare", f(r["tip_share_imm_pct"], 2), pv + f" {tag} tip share of immediate cost (%)")
        put(f"ph{tag}_r5zero", f(100 * r["share_R5_zero"], 0), pv + f" {tag} share of blocks with zero p5 threshold (%)")
    put("phJ1_first_day", pay["J1"]["first_day"], pv); put("phJ1_last_day", pay["J1"]["last_day"], pv)
for tag, sub in [("J1", "confirm/H1/K10_a0.1_p5"), ("J3", "confirm/H1/K10_a0.05_p5"), ("J4", "confirm/H2/K10_a0.1_p5")]:
    ops = load(RES / sub / "posthoc_ops.json")
    if not ops:
        continue
    pv = PH + f"results/r3/{sub}/posthoc_ops.json"; P_ = ops["policies"]
    for pp, nm in [("immediate", "imm"), ("threshold", "thr"), ("lsm", "lsm")]:
        r = P_[pp]
        put(f"ph{tag}_{nm}_dmax", f(100 * r["daily_miss_max"], 1), pv + " max daily miss (%)")
        put(f"ph{tag}_{nm}_dp99", f(100 * r["daily_miss_p99"], 1), pv + " 99th pct daily miss (%)")
        put(f"ph{tag}_{nm}_topL", f(100 * r["miss_topdecile_level"], 1), pv + " miss on top-decile base-fee days (%)")
        put(f"ph{tag}_{nm}_topV", f(100 * r["miss_topdecile_vol"], 1), pv + " miss on top-decile volatility days (%)")
        put(f"ph{tag}_{nm}_worsth", f(100 * r["worst_horizon_miss"], 1), pv + " worst horizon miss (%)")
        for w in ["shapella", "may2023"]:
            if f"miss_{w}" in r:
                put(f"ph{tag}_{nm}_{w}", f(100 * r[f"miss_{w}"], 1), pv + f" miss in window {w} (%)")
        for pi, pn in [(1.0, "1"), (4.0, "4")]:
            for Y, yn in [("immediate", "imm"), ("threshold", "thr")]:
                if pp != Y:
                    put(f"ph{tag}_{nm}_pen{pn}_vs_{yn}", f(r[f"sav_vs_{Y}_pen{pi}"], 2), pv + f" saving vs {Y} when a miss costs (1+{pi}) x its charge (%)")
    put(f"ph{tag}_ndays", str(ops["n_days"]), pv)
    _r = P_["lsm"]; _v = [_r[k] for k in ["miss_topdecile_level", "miss_topdecile_vol", "miss_shapella", "miss_may2023"] if k in _r]
    put(f"ph{tag}_lsm_subsetmax", f(100 * max(_v), 1), pv + " max Ebb miss over top-level days, top-vol days, Shapella, May 2023 (%)")
    ph_ = ops["policies"]["lsm"]["per_horizon"]; nmin = min(v[0] for v in ph_.values()) * ops["n"]
    put(f"ph{tag}_lsm_minNh", thou(round(nmin, -2)), pv + " fewest Ebb decisions in a horizon with >=1% of decisions")
    put(f"ph{tag}_lsm_boundpp", f(100 * 2 * 12 / (0.05 * nmin), 1), pv + " Prop. 1 slack 2*Theta/(eta*N_h) in points, Theta=12, eta=0.05")
pm = {}
for day in ["2024-06-12", "2025-03-12", "2025-10-15", "2023-11-15"]:
    r = load(RES / "posthoc" / f"proxy_margin_{day}.json")
    if r:
        pm[day] = r; t = day.replace("-", ""); pv = PH + f"results/r3/posthoc/proxy_margin_{day}.json"
        put(f"ph_pm_{t}_m_all", f(100 * r["margin_1_1.1"]["incl_next_all"], 1), pv + " next-block inclusion, tip/R5 in [1,1.1), all affordable txs (%)")
        put(f"ph_pm_{t}_m_ever", f(100 * r["margin_1_1.1"]["incl_next_ever"], 1), pv + " same, txs included at some point (%)")
        put(f"ph_pm_{t}_b_all", f(100 * r["below_0.9_1"]["incl_next_all"], 1), pv + " next-block inclusion, tip/R5 in [0.9,1), all (%)")
        put(f"ph_pm_{t}_b_ever", f(100 * r["below_0.9_1"]["incl_next_ever"], 1), pv + " same, included at some point (%)")
        put(f"ph_pm_{t}_top_all", f(100 * r["bins"][-1]["incl_next_all"], 1), pv + " next-block inclusion, tip/R5 >= 2, all (%)")
        for bi, b in enumerate(r["bins"]):
            for cv in ["all", "ever"]:
                put(f"ph_pm_{t}_bin{bi}_{cv}", f(100 * b[f"incl_next_{cv}"], 1) if b[f"incl_next_{cv}"] is not None else "--", pv + f" bin [{b['lo']},{b['hi']}) next-block inclusion, {cv} (%)")
            put(f"ph_pm_{t}_bin{bi}_n", thou(b["n_all"]), pv + f" bin [{b['lo']},{b['hi']}) n (all)")
        put(f"ph_pm_{t}_top_ever", f(100 * r["bins"][-1]["incl_next_ever"], 1), pv + " same, included at some point (%)")
if len(pm) == 4:
    for key, a_, b_ in [("m_all", "margin_1_1.1", "incl_next_all"), ("m_ever", "margin_1_1.1", "incl_next_ever"),
                        ("b_all", "below_0.9_1", "incl_next_all"), ("b_ever", "below_0.9_1", "incl_next_ever")]:
        v = [100 * r[a_][b_] for r in pm.values()]
        put(f"ph_pm_{key}_min", f(min(v), 1), PH + "min over the 4 proxy_margin days"); put(f"ph_pm_{key}_max", f(max(v), 1), PH + "max over the 4 days")
for tag, sub in [("J1", "confirm/H1/K10_a0.1_p5"), ("J4", "confirm/H2/K10_a0.1_p5"), ("J3", "confirm/H1/K10_a0.05_p5"), ("H1a01", "posthoc/ph_H1/K10_a0.01_p5")]:
    pa = load(RES / sub / "proxy_adjusted.json")
    if pa:
        pv = PH + f"results/r3/{sub}/proxy_adjusted.json (Dumpster day {pa['day']})"
        for pp, nm in [("immediate", "imm"), ("threshold", "thr"), ("lsm", "lsm")]:
            r = pa["policies"][pp]
            put(f"ph{tag}_{nm}_adj_ever", f(100 * r["adj_miss_ever"], 1), pv + " margin-adjusted miss, ever-included curve (%)")
            put(f"ph{tag}_{nm}_adj_all", f(100 * r["adj_miss_all"], 1), pv + " margin-adjusted miss, all-transactions curve (%)")
            put(f"ph{tag}_{nm}_margin", f(100 * r["share_incl_at_margin"], 1), pv + " share of proxy inclusions with tip/R5 in [1,1.1) (%)")
        put(f"ph{tag}_adj_day", pa["day"], pv)
# ---- POST-HOC alpha sweep (frozen run_eval.py with other alpha) and extra baselines (run_eval_ext.py)
AL = {"01": "0.01", "02": "0.02", "05": "0.05"}
for X, base in [("H1", "posthoc/ph_H1"), ("H2", "posthoc/ph_H2"), ("dA", "posthoc/ph_dev_A"), ("dB", "posthoc/ph_dev_B")]:
    for an, av in AL.items():
        sub = f"{base}/K10_a{av}_p5"; sm = load(RES / sub / "summary.json")
        if not sm:
            continue
        pv = PH + f"results/r3/{sub}"; P_ = sm["policies"]; ci = P_["immediate"]["cost_mean"]
        for pp, nm in [("immediate", "imm"), ("dip", "dip"), ("threshold", "thr"), ("lsm", "lsm"), ("oracle", "oracle")]:
            put(f"ph{X}a{an}_{nm}_sav", f(100 * (1 - P_[pp]["cost_mean"] / ci), 2), pv + "/summary.json saving vs immediate (%)")
            put(f"ph{X}a{an}_{nm}_miss", f(100 * P_[pp]["miss"], 1 if X[0] == "H" and X != "H2" else 2), pv + "/summary.json miss (%)")
        put(f"ph{X}a{an}_lsm_vs_thr", f(100 * (1 - P_["lsm"]["cost_mean"] / P_["threshold"]["cost_mean"]), 2), pv + " 1 - lsm/threshold (%)")
        st = load(RES / sub / "stats_lsm.json")
        if st:
            for Y, yn in [("threshold", "thr"), ("immediate", "imm")]:
                c = st["comparisons"][Y]
                put(f"ph{X}a{an}_vs_{yn}_sav", f(c["saving_pct"], 2), pv + f"/stats_lsm.json vs {Y}")
                put(f"ph{X}a{an}_vs_{yn}_lo", f(c["ci95_pct"][0], 2), pv + "/stats_lsm.json"); put(f"ph{X}a{an}_vs_{yn}_hi", f(c["ci95_pct"][1], 2), pv + "/stats_lsm.json")
        ops = load(RES / sub / "posthoc_ops.json")
        if ops:
            for pi, pn in [(1.0, "1"), (4.0, "4")]:
                for Y, yn in [("immediate", "imm"), ("threshold", "thr")]:
                    put(f"ph{X}a{an}_lsm_pen{pn}_vs_{yn}", f(ops["policies"]["lsm"][f"sav_vs_{Y}_pen{pi}"], 2), pv + f"/posthoc_ops.json miss penalty pi={pi}")
            put(f"ph{X}a{an}_lsm_dmax", f(100 * ops["policies"]["lsm"]["daily_miss_max"], 1), pv + "/posthoc_ops.json max daily miss (%)")
            put(f"ph{X}a{an}_lsm_worsth", f(100 * ops["policies"]["lsm"]["worst_horizon_miss"], 1), pv + "/posthoc_ops.json worst horizon miss (%)")
    sub = f"{base}/K10_a0.1_p5_ext"; sm = load(RES / sub / "summary.json")
    if sm:
        pv = PH + f"results/r3/{sub}"; P_ = sm["policies"]; ci = P_["immediate"]["cost_mean"]
        st = load(RES / sub / "posthoc_stats.json")
        for pp in ["lsm_lin", "gasrule", "gas_ema", "thr_step", "forecast"]:
            nm = pp.replace("_", "")
            put(f"ph{X}_ext_{nm}_sav", f(100 * (1 - P_[pp]["cost_mean"] / ci), 2), pv + "/summary.json saving vs immediate (%)")
            put(f"ph{X}_ext_{nm}_miss", f(100 * P_[pp]["miss"], 1), pv + "/summary.json miss (%)")
            if st:
                c = st["vs"][pp]
                put(f"ph{X}_ext_{nm}_vs", f(c["saving_pct"], 2), pv + f"/posthoc_stats.json Ebb saving over {pp} (%)")
                put(f"ph{X}_ext_{nm}_lo", f(c["ci95_pct"][0], 2), pv + "/posthoc_stats.json"); put(f"ph{X}_ext_{nm}_hi", f(c["ci95_pct"][1], 2), pv + "/posthoc_stats.json")
                put(f"ph{X}_ext_{nm}_daywin", f(100 * c["day_win_share"], 0), pv + "/posthoc_stats.json share of days Ebb cheaper (%)")
        if st:
            v = [st["vs"][q]["saving_pct"] for q in ["lsm_lin", "gasrule", "gas_ema", "thr_step", "forecast"]]
            put(f"ph{X}_ext_minvs", f(min(v), 2), pv + " smallest Ebb saving over the five extra baselines (%)")

# ---- POST-HOC wallet-tip immediate broadcast (posthoc_wallet.py), matched miss (posthoc_matched.py), margin detail
for X in ["dA", "dB", "H1", "H2"]:
    w = load(RES / "posthoc" / f"wallet_{X}.json")
    if not w:
        continue
    pv = PH + f"results/r3/posthoc/wallet_{X}.json"
    put(f"phW{X}_imm_tipshare", f(100 * w["immediate_calibrated"]["tip_share"], 2), pv + " tip share of immediate (calibrated tip) cost (%)")
    for q in ["p25", "p50", "p75"]:
        r = w["wallet"][q]
        put(f"phW{X}_{q}_cost", f(r["cost"], 3 if X[0] == "H" and X != "H2" else 4), pv + f" wallet {q} cost, gwei per gas")
        put(f"phW{X}_{q}_miss", f(100 * r["miss"], 3), pv + f" wallet {q} miss (%)")
        put(f"phW{X}_{q}_tipshare", f(100 * r["tip_share"], 1), pv + f" wallet {q} tip share of its cost (%)")
        put(f"phW{X}_{q}_vs", f(r["ebb_saving_pct"], 2), pv + f" Ebb (alpha 0.1) saving over wallet {q} (%)")
        put(f"phW{X}_{q}_lo", f(r["ebb_ci95_pct"][0], 2), pv); put(f"phW{X}_{q}_hi", f(r["ebb_ci95_pct"][1], 2), pv)
        put(f"phW{X}_{q}_daywin", f(100 * r["ebb_day_win"], 0), pv + " share of days Ebb cheaper (%)")
        put(f"phW{X}_{q}_immvs", f(r["imm_calibrated_saving_pct"], 2), pv + f" immediate with calibrated deadline tip: saving over wallet {q} (%)")
        if "ebb_strict_saving_pct" in r:
            put(f"phW{X}_{q}_svs", f(r["ebb_strict_saving_pct"], 2), pv + f" Ebb (alpha 0.01) saving over wallet {q} (%)")
            put(f"phW{X}_{q}_slo", f(r["ebb_strict_ci95_pct"][0], 2), pv); put(f"phW{X}_{q}_shi", f(r["ebb_strict_ci95_pct"][1], 2), pv)
w = load(RES / "posthoc" / "wallet_H1.json")
if w:
    put("phWH1_p50_gwei", f(w["wallet"]["p50"]["cost"] - w["ebb"]["cost"], 2), PH + "results/r3/posthoc/wallet_H1.json wallet p50 cost - Ebb (alpha 0.1) cost, gwei per gas")
    put("phWH1_p50_gwei_strict", f(w["wallet"]["p50"]["cost"] - w["ebb_strict"]["cost"], 2), PH + "results/r3/posthoc/wallet_H1.json wallet p50 cost - Ebb (alpha 0.01) cost, gwei per gas")
    put("phWH1_p50_gwei_ratio", f((w["wallet"]["p50"]["cost"] - w["ebb"]["cost"]) / (w["immediate_calibrated"]["cost"] - w["ebb"]["cost"]), 1), PH + "ratio of the wallet-p50 gap to the timing gap (both vs Ebb alpha 0.1)")
    put("phWH1_p50_baseshare", f(100 * (1 - w["wallet"]["p50"]["tip_share"]), 1), PH + "results/r3/posthoc/wallet_H1.json base-fee share of the wallet p50 cost (%)")
put("bound_N_1pp", thou(round(2 * 12 / (0.05 * 0.01))), "Prop. 1: N_h at which the slack 2*Theta/(eta*N_h) equals 1 point (Theta=12, eta=0.05)")
put("bound_N_wallet", thou(1000), "illustrative per-horizon transaction count used in the text")
put("bound_pp_wallet", f(100 * 2 * 12 / (0.05 * 1000), 0), "Prop. 1 slack 2*Theta/(eta*N_h) in points at N_h=1,000")
_wm = [100 * load(RES / "posthoc" / f"wallet_{X}.json")["wallet"][q]["miss"] for X in ["dA", "dB", "H1", "H2"] for q in ["p25", "p50", "p75"]
       if (RES / "posthoc" / f"wallet_{X}.json").exists()]
if _wm:
    put("phW_maxmiss", f(max(_wm), 3), PH + "max wallet-tip miss (%) over dA, dB, H1, H2 and q in 25/50/75 (wallet_*.json)")
for X in ["dA", "dB", "H1", "H2", "H1a01", "H2a01"]:
    e = load(RES / "posthoc" / "bump" / f"eval_{X}.json")
    if not e:
        continue
    pv = PH + f"results/r3/posthoc/bump/eval_{X}.json"
    put(f"phB{X}_ebb_miss", f(100 * e["ebb_miss"], 1), pv + " Ebb miss (%)")
    for nm in ["limit", "rbf"]:
        r = e["policies"][nm]
        put(f"phB{X}_{nm}_vs", f(r["ebb_vs_pct"], 2), pv + f" Ebb saving over the {nm} baseline (%)")
        put(f"phB{X}_{nm}_lo", f(r["ebb_ci95"][0], 2), pv); put(f"phB{X}_{nm}_hi", f(r["ebb_ci95"][1], 2), pv)
        put(f"phB{X}_{nm}_miss", f(100 * r["miss"], 1), pv + f" {nm} miss (%)")
        put(f"phB{X}_{nm}_savimm", f(r["sav_vs_imm_pct"], 2), pv + f" {nm} saving vs immediate (%)")
        put(f"phB{X}_{nm}_daywin", f(100 * r["ebb_daywin"], 0), pv + " share of days Ebb cheaper (%)")
_sel = load(RES / "posthoc" / "bump" / "selected.json")
if _sel:
    pv = PH + "results/r3/posthoc/bump/selected.json (tuned on development windows A and B)"
    for al, an in [("0.1", "a1"), ("0.01", "a01")]:
        for nm in ["limit", "rbf"]:
            q = _sel["selected"][al][nm]
            put(f"phBsel_{an}_{nm}_rho", f(q["rho"], 2).rstrip("0").rstrip("."), pv)
            put(f"phBsel_{an}_{nm}_m", str(q["m"]), pv)
            if nm == "limit":
                put(f"phBsel_{an}_{nm}_kappa", f(100 * q["kappa"], 0), pv + " cap relative to the next base fee (%)")
mm = load(RES / "posthoc" / "matched_miss.json")
if mm:
    pv = PH + "results/r3/posthoc/matched_miss.json"
    put("phM_sav", f(mm["ebb_a005_vs_imm_a01_saving_pct"], 2), pv + " Ebb (alpha 0.05, J3) saving over immediate (alpha 0.1, J1), same decisions (%)")
    put("phM_ebb_adj_ever", f(100 * mm["ebb_a005_adj_miss"][0], 1), pv); put("phM_ebb_adj_all", f(100 * mm["ebb_a005_adj_miss"][1], 1), pv)
    put("phM_imm_adj_ever", f(100 * mm["imm_a01_adj_miss"][0], 1), pv); put("phM_imm_adj_all", f(100 * mm["imm_a01_adj_miss"][1], 1), pv)
for tag in ["dA", "H1", "H1a01"]:
    md = load(RES / "posthoc" / f"margin_detail_{tag}.json")
    if not md:
        continue
    pv = PH + f"results/r3/posthoc/margin_detail_{tag}.json"
    for pp, nm in [("immediate", "imm"), ("threshold", "thr"), ("lsm", "lsm")]:
        r = md["policies"][pp]
        put(f"phMD{tag}_{nm}_margin", f(100 * r["share_incl_at_margin"], 1), pv + " share of proxy inclusions at tip/R5 in [1,1.1) (%)")
        for hl, hn in [("h=K", "hK"), ("h=2..K-1", "hmid"), ("h=1", "h1")]:
            b = r["by_h"][hl]
            put(f"phMD{tag}_{nm}_{hn}_share", f(100 * b["share_of_inclusions"], 1), pv + f" share of inclusions broadcast with {hl} (%)")
            put(f"phMD{tag}_{nm}_{hn}_margin", f(100 * b["margin_share"], 1) if b["margin_share"] is not None else "--", pv + f" margin share among {hl} (%)")
        put(f"phMD{tag}_{nm}_gasprev", f(r["mean_gasused_before_broadcast"], 2), pv + " mean gas-used ratio of the block before broadcast")
    w = md["wallet_p50"]
    put(f"phMD{tag}_wal_margin", f(100 * w["share_incl_at_margin"], 1), pv + " wallet p50: margin share (%)")
    put(f"phMD{tag}_wal_adj_ever", f(100 * w["adj_miss_ever"], 3), pv + " wallet p50: margin-adjusted miss, ever curve (%)")
    put(f"phMD{tag}_wal_adj_all", f(100 * w["adj_miss_all"], 3), pv + " wallet p50: margin-adjusted miss, all curve (%)")
# ------------------------------------------------------------------ write atomically
lines = [f"% Auto-generated by code/r3/write_numbers_r3.py on {datetime.datetime.now(datetime.timezone.utc).isoformat()}. Do not edit by hand."]
for k in sorted(K):
    v, p = K[k]
    lines.append(f"\\defres{{{k}}}{{{v}}}  % {p}")
tmp = OUT.with_suffix(".tmp")
tmp.write_text("\n".join(lines) + "\n"); os.replace(tmp, OUT)
print(f"wrote {len(K)} keys to {OUT}")
