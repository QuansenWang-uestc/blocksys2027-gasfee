"""Check the feeHistory approximation of geth's tip oracle against the exact rule on full blocks.
Exact rule (go-ethereum eth/gasprice, FullNodeGPO): for each of the last 20 blocks take the 3 lowest effective
tips (ignoring txs sent by the block's coinbase and tips < 2 wei), pool them and take the 60th percentile
(index (n-1)*60/100 of the sorted list), capped at 500 gwei.
Samples: 12 decision times spread evenly over the Ethereum test split.  Raw blocks are cached under
data/raw/eth_fullblocks/.  Output: results/geth_check.json"""
import sys, json, gzip, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_feehistory import rpc
import numpy as np
import core
ROOT = core.ROOT
EPS_ = ["https://eth.drpc.org", "https://rpc.mevblocker.io", "https://eth-pokt.nodies.app", "https://mainnet.gateway.tenderly.co"]
raw = ROOT / "data" / "raw" / "eth_fullblocks"; raw.mkdir(parents=True, exist_ok=True)


def get_block(b):
    f = raw / f"b_{b}.json.gz"
    if f.exists():
        return json.load(gzip.open(f, "rt"))
    for i in range(12):
        ep = EPS_[i % len(EPS_)]
        try:
            r = rpc(ep, "eth_getBlockByNumber", [hex(b), True])["result"]
            assert int(r["number"], 16) == b
            with gzip.open(f, "wt") as fh:
                json.dump({"endpoint": ep, "block": r}, fh)
            time.sleep(0.3)
            return {"endpoint": ep, "block": r}
        except Exception as ex:
            time.sleep(2)
    raise RuntimeError(b)


def lowest_tips(blk):
    base = int(blk["baseFeePerGas"], 16); cb = blk["miner"].lower(); tips = []
    for tx in blk["transactions"]:
        if tx["from"].lower() == cb:
            continue
        if "maxPriorityFeePerGas" in tx:
            tip = min(int(tx["maxPriorityFeePerGas"], 16), int(tx["maxFeePerGas"], 16) - base)
        else:
            tip = int(tx["gasPrice"], 16) - base
        if tip < 2:
            continue
        tips.append(tip)
    return sorted(tips)[:3]


d = core.load("eth")
te = np.where(core.split_mask(d, "eth", "test"))[0]
pts = te[np.linspace(0, len(te) - 1, 12).astype(int)]
approx = core.geth_style(d)
out = []
for i in pts:
    b = int(d["block"][i])
    samples = []
    for bb in range(b - 19, b + 1):
        samples += lowest_tips(get_block(bb)["block"])
    samples.sort()
    exact = min(samples[(len(samples) - 1) * 60 // 100], 500 * 10 ** 9) / 1e9 if samples else None
    out.append({"block": b, "exact_gwei": exact, "approx_gwei": float(approx[i]), "n_samples": len(samples)})
    print(out[-1], flush=True)
(ROOT / "results" / "geth_check.json").write_text(json.dumps(out, indent=1))
