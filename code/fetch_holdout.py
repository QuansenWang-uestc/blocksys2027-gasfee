#!/usr/bin/env python3
"""Download eth_feeHistory in 1024-block chunks from public JSON-RPC endpoints.

HOLDOUT variant (round 3): writes to data/holdout_raw/<chain>/ instead. Every raw response is cached as data/raw/<chain>/fh_<newestBlock>.json.gz together with the
request (endpoint, params, UTC time).  Re-running skips cached chunks.  No personal data is sent;
a generic User-Agent is used.  Endpoints are used round-robin, one request at a time per endpoint.

Usage: fetch_feehistory.py <chain> <first_block> <last_block> [--threads 3]
"""
import gzip, json, sys, time, threading, queue, random, argparse, datetime
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PCTS = [0, 1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 95, 99]
ENDPOINTS = {
    "eth": ["https://eth.drpc.org", "https://rpc.mevblocker.io", "https://eth-pokt.nodies.app",
            "https://mainnet.gateway.tenderly.co", "https://api.zan.top/eth-mainnet"],
    "base": ["https://mainnet.base.org", "https://base.drpc.org", "https://base.gateway.tenderly.co",
             "https://base-pokt.nodies.app", "https://api.zan.top/base-mainnet", "https://base-mainnet.public.blastapi.io"],
}
UA = "Mozilla/5.0 (compatible; research-data-fetch)"


def rpc(url, method, params, timeout=60):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def valid(res, newest, n):
    try:
        r = res["result"]
        return (int(r["oldestBlock"], 16) == newest - n + 1 and len(r["gasUsedRatio"]) == n
                and len(r["reward"]) == n and len(r["baseFeePerGas"]) == n + 1
                and all(len(x) == len(PCTS) for x in r["reward"]))
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chain"); ap.add_argument("first", type=int); ap.add_argument("last", type=int)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--descending", action="store_true")
    a = ap.parse_args()
    out = ROOT / "data" / "holdout_raw" / a.chain; out.mkdir(parents=True, exist_ok=True)
    # chunks aligned to multiples of 1024: newest = first+1023, ...
    jobs = queue.Queue()
    todo = 0
    b = a.first; lst = []
    while b + 1023 <= a.last:
        newest = b + 1023
        if not (out / f"fh_{newest}.json.gz").exists():
            lst.append(newest); todo += 1
        b += 1024
    for newest in (lst[::-1] if a.descending else lst):
        jobs.put(newest)
    print(f"{todo} chunks to fetch", flush=True)
    eps = list(ENDPOINTS[a.chain]); bad = {e: 0 for e in eps}; lock = threading.Lock(); done = [0]
    ep_q = queue.Queue()
    for e in eps:
        ep_q.put(e)

    def worker():
        while True:
            try:
                newest = jobs.get_nowait()
            except queue.Empty:
                return
            if (out / f"fh_{newest}.json.gz").exists():
                jobs.task_done(); continue
            for attempt in range(30):
                ep = ep_q.get()
                t0 = time.time()
                try:
                    res = rpc(ep, "eth_feeHistory", [hex(1024), hex(newest), PCTS])
                    ok = valid(res, newest, 1024)
                except Exception as ex:
                    res, ok = {"exception": str(ex)[:200]}, False
                dt = time.time() - t0
                if ok:
                    rec = {"chain": a.chain, "endpoint": ep, "method": "eth_feeHistory",
                           "params": [1024, newest, PCTS], "fetched_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                           "result": res["result"]}
                    tmp = out / f"fh_{newest}.json.gz.tmp"
                    with gzip.open(tmp, "wt") as f:
                        json.dump(rec, f)
                    tmp.rename(out / f"fh_{newest}.json.gz")
                    time.sleep(0.1)
                    ep_q.put(ep)
                    with lock:
                        done[0] += 1
                        if done[0] % 50 == 0:
                            print(time.strftime("%H:%M:%S"), "done", done[0], "/", todo, "last", newest, ep, f"{dt:.1f}s", flush=True)
                    break
                else:
                    with lock:
                        bad[ep] += 1
                        print("fail", ep, newest, str(res)[:160], flush=True)
                    # back off this endpoint before returning it to the pool
                    threading.Timer(10 + 5 * random.random(), ep_q.put, args=(ep,)).start()
            jobs.task_done()

    ths = [threading.Thread(target=worker) for _ in range(a.threads)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    print("finished; failures per endpoint:", bad, flush=True)


if __name__ == "__main__":
    main()
