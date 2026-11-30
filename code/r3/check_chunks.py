"""Verify holdout chunk files: gzip + JSON + structure (oldestBlock, lengths). Prints only bad file names; deletes them with --delete."""
import gzip, json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
raw = Path(__file__).resolve().parents[2] / "data" / "holdout_raw" / "eth"
def ok(f):
    try:
        r = json.load(gzip.open(f, "rt"))["result"]; newest = int(f.name[3:-8])
        return int(r["oldestBlock"], 16) == newest - 1023 and len(r["reward"]) == 1024 and len(r["baseFeePerGas"]) == 1025 and all(len(x) == 18 for x in r["reward"])
    except Exception:
        return False
files = sorted(raw.glob("fh_*.json.gz"))
with ThreadPoolExecutor(3) as ex:
    res = list(ex.map(ok, files))
bad = [f for f, g in zip(files, res) if not g]
print("checked", len(files), "bad", len(bad), [b.name for b in bad])
if "--delete" in sys.argv:
    for b in bad: b.unlink()
