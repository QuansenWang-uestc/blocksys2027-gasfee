"""Cross-check that different public endpoints return identical eth_feeHistory data for the same chunks."""
import json, sys, gzip, datetime
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from fetch_feehistory import rpc, PCTS, ENDPOINTS
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
chain = sys.argv[1]; newest_list = [int(x) for x in sys.argv[2].split(',')]
report = []
for newest in newest_list:
    res = {}
    for ep in ENDPOINTS[chain]:
        try:
            r = rpc(ep, "eth_feeHistory", [hex(1024), hex(newest), PCTS])["result"]
            res[ep] = r
        except Exception as ex:
            res[ep] = None
    ref = next(v for v in res.values() if v)
    for ep, r in res.items():
        if r is None:
            report.append((newest, ep, 'no-response')); continue
        same_bf = r['baseFeePerGas'] == ref['baseFeePerGas']
        same_gu = [round(x, 9) for x in r['gasUsedRatio']] == [round(x, 9) for x in ref['gasUsedRatio']]
        nrew = sum(int(a, 16) != int(b, 16) for ra, rb in zip(r['reward'], ref['reward']) for a, b in zip(ra, rb))
        report.append((newest, ep, f'basefee_equal={same_bf} gasused_equal={same_gu} reward_mismatches={nrew}/{1024*len(PCTS)}'))
out = ROOT / 'results' / f'provider_check_{chain}.txt'
with open(out, 'a') as f:
    f.write(f'# {datetime.datetime.now(datetime.UTC).isoformat()} chain={chain}\n')
    for row in report:
        f.write('\t'.join(map(str, row)) + '\n')
print(open(out).read())
