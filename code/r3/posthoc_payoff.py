"""POST-HOC: absolute value of the J1 and J4 savings.
- gwei per gas, USD per 21,000-gas transfer and USD per 1M gas, using the daily ETH/USDT close of the decision day
  (data/eth_usd_daily.json). Block dates: post-Merge slots are 12 s; dates are interpolated linearly between the Merge block
  (15,537,394 at 1663224179 UTC) and the sampled development headers (data/eth_headers.json), and extrapolated with 12 s
  per block after the last header.
- Extra delay of each policy vs immediate broadcast (inclusion block - decision block, mean, x 12 s).
- Volume of large public senders from the Mempool Dumpster: per day, the number of included plain transfers (gas limit
  exactly 21,000, i.e. gas used exactly 21,000) of the k-th largest sender, and the total included gas limit of the k-th
  largest sender (an upper bound on gas used). No addresses are written.
Output: results/r3/posthoc_payoff.json"""
import json, zipfile, numpy as np, pandas as pd, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / "results" / "r3"
px = json.loads((ROOT / "data" / "eth_usd_daily.json").read_text())["close"]
hd = np.array(json.loads((ROOT / "data" / "eth_headers.json").read_text())["headers"], dtype=np.int64)
xb = np.concatenate([[15_537_394], hd[:, 0]]); xt = np.concatenate([[1_663_224_179], hd[:, 1]])


def block_time(b):
    t = np.interp(b, xb, xt)
    return np.where(b > xb[-1], xt[-1] + 12 * (b - xb[-1]), t)


def day_price(b):
    days = [datetime.datetime.fromtimestamp(int(t), datetime.timezone.utc).strftime("%Y-%m-%d") for t in block_time(b)]
    return np.array([px[d] for d in days]), days


out = {}
for tag, sub in [("J1", "confirm/H1/K10_a0.1_p5"), ("J4", "confirm/H2/K10_a0.1_p5"), ("J3", "confirm/H1/K10_a0.05_p5")]:
    d = RES / sub; Z = {p: np.load(d / f"{p}.npz") for p in ["immediate", "threshold", "lsm", "oracle"]}
    blk = Z["immediate"]["block"]
    ub, inv = np.unique(blk // 7200, return_inverse=True)            # price per block-day (exact enough for USD averages)
    pr_u, days_u = day_price(ub * 7200 + 3600); pr = pr_u[inv]
    cost = {p: (Z[p]["base"] + Z[p]["tip"]).astype(np.float64) for p in Z}
    r = {"first_day": min(days_u), "last_day": max(days_u), "eth_usd_mean": float(pr.mean()),
         "eth_usd_min": float(pr_u.min()), "eth_usd_max": float(pr_u.max()),
         "imm_cost_gwei": float(cost["immediate"].mean()), "tip_share_imm_pct": float(100 * Z["immediate"]["tip"].mean() / cost["immediate"].mean())}
    for p in ["threshold", "lsm", "oracle"]:
        sv = cost["immediate"] - cost[p]                              # gwei per gas, per decision
        r[p] = {"gwei_per_gas": float(sv.mean()),
                "usd_per_transfer": float((sv * pr).mean() * 21_000e-9),
                "usd_per_mgas": float((sv * pr).mean() * 1e6 * 1e-9),
                "usd_per_transfer_vs_threshold": float(((cost["threshold"] - cost[p]) * pr).mean() * 21_000e-9) if p == "lsm" else None}
    for p in ["immediate", "threshold", "lsm"]:
        z = Z[p]; incl = z["incl"].astype(float); incl[incl < 0] = 11        # misses: rebroadcast after the deadline
        r[f"delay_blocks_{p}"] = float(incl.mean())
    r["extra_delay_s_lsm"] = 12 * (r["delay_blocks_lsm"] - r["delay_blocks_immediate"])
    out[tag] = r
# large public senders (Mempool Dumpster); first-seen day, included transactions only
vol = {}
for day in ["2023-11-15", "2024-06-12", "2025-03-12", "2025-10-15"]:
    z = zipfile.ZipFile(ROOT / "data" / "mempool_dumpster" / f"{day}.csv.zip")
    df = pd.read_csv(z.open(z.namelist()[0]), usecols=["from", "gas", "included_at_block_height"])
    df = df[df.included_at_block_height > 0]
    tr = df[df.gas == 21_000].groupby("from").size().sort_values(ascending=False).values
    gl = df.groupby("from").gas.sum().sort_values(ascending=False).values
    vol[day] = {"transfers_rank1": int(tr[0]), "transfers_rank10": int(tr[9]), "transfers_rank100": int(tr[99]),
                "gaslimit_rank1": int(gl[0]), "gaslimit_rank10": int(gl[9]), "gaslimit_rank100": int(gl[99]),
                "n_senders": int(df["from"].nunique()), "n_included": int(len(df))}
out["senders"] = vol
# per-year value for the 10th-largest plain-transfer sender, at the J1 / J4 per-gas savings and mean prices
for tag, day in [("J1", "2023-11-15"), ("J4", "2025-10-15")]:
    r = out[tag]; n = vol[day]["transfers_rank10"]
    r["rank10_transfers_per_day"] = n
    r["rank10_usd_per_year_vs_imm"] = n * 365 * r["lsm"]["usd_per_transfer"]
    r["rank10_usd_per_year_vs_thr"] = n * 365 * r["lsm"]["usd_per_transfer_vs_threshold"]
# share of blocks whose p5 threshold is zero (any tip is enough), per held-out period
for tag, arr, lo, hi in [("J1", "r3_holdout_merge_w.npz", 16_320_000, 18_799_800), ("J4", "r3_holdout_tail_w.npz", 26_445_184, 26_517_800)]:
    A = np.load(ROOT / "data" / arr); m = (A["block"] >= lo) & (A["block"] < hi)
    out[tag]["share_R5_zero"] = float((A["R5w"][m] == 0).mean())
(RES / "posthoc_payoff.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
