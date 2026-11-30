"""POST-HOC: daily ETH/USDT closing prices from the public Binance market-data mirror
(data-api.binance.vision, no key, generic User-Agent) for converting gwei savings to USD. Output data/eth_usd_daily.json."""
import json, time, urllib.request, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
UA = {"User-Agent": "Mozilla/5.0 (compatible; research-data-fetch)"}
start = int(datetime.datetime(2022, 9, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000); out = {}
while True:
    url = f"https://data-api.binance.vision/api/v3/klines?symbol=ETHUSDT&interval=1d&limit=1000&startTime={start}"
    rows = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read())
    if not rows:
        break
    for r in rows:
        out[datetime.datetime.fromtimestamp(r[0] / 1000, datetime.timezone.utc).strftime("%Y-%m-%d")] = float(r[4])
    start = rows[-1][0] + 86_400_000
    if len(rows) < 1000:
        break
    time.sleep(1)
meta = {"source": "https://data-api.binance.vision/api/v3/klines symbol=ETHUSDT interval=1d (close, UTC days)",
        "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "close": out}
(ROOT / "data" / "eth_usd_daily.json").write_text(json.dumps(meta, indent=0))
print(len(out), min(out), max(out))
