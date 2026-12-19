"""Download AEMO NSW1 half-hourly price and demand for the Ausgrid period.

    python scripts/fetch_aemo.py            # Jul 2010 .. Jun 2013
    python scripts/fetch_aemo.py 201207 201306
"""
import sys
import time
from pathlib import Path

import requests

URL = "https://aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{ym}_{region}.csv"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "aemo"


def months(start: str, end: str):
    y, m = int(start[:4]), int(start[4:])
    while f"{y}{m:02d}" <= end:
        yield f"{y}{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def main(start="201007", end="201306", region="NSW1"):
    OUT.mkdir(parents=True, exist_ok=True)
    for ym in months(start, end):
        dest = OUT / f"PRICE_AND_DEMAND_{ym}_{region}.csv"
        if dest.exists():
            continue
        r = requests.get(URL.format(ym=ym, region=region), timeout=60,
                         headers={"User-Agent": "Mozilla/5.0 (research; CENG473)"})
        r.raise_for_status()
        dest.write_bytes(r.content)
        print("saved", dest.name)
        time.sleep(0.5)


if __name__ == "__main__":
    main(*sys.argv[1:])
