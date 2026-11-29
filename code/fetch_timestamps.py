#!/usr/bin/env python3
"""Fetch block headers (timestamp, gasLimit) every `step` blocks with batched eth_getBlockByNumber calls.
Output: data/<chain>_headers.json (list of [block, timestamp, gasLimit]) plus endpoint/time metadata."""
import json, sys, time, datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_feehistory import UA
import urllib.request
ROOT = Path(__file__).resolve().parents[1]
chain, first, last, step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ep = {"eth": ["https://eth.drpc.org", "https://rpc.mevblocker.io", "https://eth-pokt.nodies.app"],
      "base": ["https://base-pokt.nodies.app", "https://base-mainnet.public.blastapi.io", "https://base.drpc.org", "https://base.gateway.tenderly.co"]}[chain]
out = ROOT / "data" / f"{chain}_headers.json"
have = {}
if out.exists():
    for b, ts, gl in json.loads(out.read_text())["headers"]:
        have[b] = (ts, gl)
blocks = [b for b in range(first, last + 1, step) if b not in have]
print(len(blocks), "headers to fetch", flush=True)
B = int(sys.argv[5]) if len(sys.argv) > 5 else 50; i = 0; e = 0
while i < len(blocks):
    batch = blocks[i:i + B]
    body = json.dumps([{"jsonrpc": "2.0", "id": j, "method": "eth_getBlockByNumber", "params": [hex(b), False]} for j, b in enumerate(batch)]).encode()
    url = ep[e % len(ep)]
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "User-Agent": UA})
        res = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
        got = {x["id"]: x["result"] for x in res if x.get("result")}
        assert len(got) == len(batch)
        for j, b in enumerate(batch):
            r = got[j]; assert int(r["number"], 16) == b
            have[b] = (int(r["timestamp"], 16), int(r["gasLimit"], 16))
        i += B; time.sleep(0.5)
    except Exception as ex:
        print("fail", url, str(ex)[:120], flush=True); e += 1; time.sleep(3)
    if i % 1000 == 0:
        out.write_text(json.dumps({"chain": chain, "endpoints": ep, "step": step, "fetched_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                                   "headers": sorted([[b, *v] for b, v in have.items()])}))
out.write_text(json.dumps({"chain": chain, "endpoints": ep, "step": step, "fetched_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                           "headers": sorted([[b, *v] for b, v in have.items()])}))
print("done", len(have), flush=True)
