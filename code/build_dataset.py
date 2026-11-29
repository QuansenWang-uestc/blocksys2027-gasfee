#!/usr/bin/env python3
"""Assemble cached eth_feeHistory chunks into one contiguous per-chain array file.

Output data/<chain>_fees.npz with
  block      int64  block numbers (contiguous)
  base_fee   float  base fee of each block (gwei)
  next_base  float  base fee of the following block (gwei; known once the block is sealed)
  gas_used   float  gasUsedRatio
  reward     float  [N, P] gas-weighted effective priority-fee percentiles (gwei)
  pcts       int    the P requested percentiles
  blob_base, blob_used (if present, else NaN)
Only chunks inside [first, last] are used; the script stops at the first gap and reports it.
"""
import gzip, json, sys, argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("chain"); ap.add_argument("first", type=int); ap.add_argument("last", type=int)
    a = ap.parse_args()
    raw = ROOT / "data" / "raw" / a.chain
    files = {}
    for f in raw.glob("fh_*.json.gz"):
        files[int(f.name[3:-8])] = f
    b = a.first; blocks = []; bf = []; nb = []; gu = []; rw = []; bb = []; bu = []; endpoints = {}
    pcts = None
    while b + 1023 <= a.last:
        newest = b + 1023
        if newest not in files:
            print("GAP: missing chunk ending at", newest); break
        d = json.load(gzip.open(files[newest], "rt")); r = d["result"]
        endpoints[d["endpoint"]] = endpoints.get(d["endpoint"], 0) + 1
        if pcts is None:
            pcts = d["params"][2]
        assert int(r["oldestBlock"], 16) == b
        base = [int(x, 16) / 1e9 for x in r["baseFeePerGas"]]
        blocks.append(np.arange(b, b + 1024)); bf.append(base[:-1]); nb.append(base[1:])
        gu.append(r["gasUsedRatio"]); rw.append(np.array([[int(x, 16) for x in row] for row in r["reward"]], dtype=np.float64) / 1e9)
        if "baseFeePerBlobGas" in r:
            bb.append([int(x, 16) / 1e9 for x in r["baseFeePerBlobGas"][:-1]]); bu.append(r["blobGasUsedRatio"])
        else:
            bb.append([np.nan] * 1024); bu.append([np.nan] * 1024)
        b += 1024
    out = ROOT / "data" / f"{a.chain}_fees.npz"
    np.savez_compressed(out, block=np.concatenate(blocks), base_fee=np.concatenate(bf), next_base=np.concatenate(nb),
                        gas_used=np.concatenate(gu).astype(float), reward=np.concatenate(rw, axis=0), pcts=np.array(pcts),
                        blob_base=np.concatenate(bb).astype(float), blob_used=np.concatenate(bu).astype(float))
    n = sum(len(x) for x in blocks)
    meta = {"chain": a.chain, "first_block": a.first, "last_block": int(blocks[-1][-1]), "n_blocks": n,
            "chunks": len(blocks), "endpoints_used": endpoints, "percentiles": pcts}
    (ROOT / "data" / f"{a.chain}_fees_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
