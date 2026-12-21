"""Download the EKZ Swiss residential dataset (Zenodo 10.5281/zenodo.21398769, CC BY 4.0).

    python scripts/fetch_ekz.py

Downloads dataset.zip (about 900 MB), checks its MD5 and extracts metadata.csv and
tariff_data.csv. Meter files stay in the zip; data.py reads them from there.
If the download fails, get dataset.zip from the Zenodo page by hand, put it in
data/raw/ekz/ and run this script again.
"""
import hashlib
import zipfile
from pathlib import Path

import requests

URL = "https://zenodo.org/records/21398769/files/dataset.zip?download=1"
MD5 = "dd40d5e24aee2a3563bc36285b463dbd"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "ekz"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "metadata.csv").exists():
        print("already extracted:", OUT)
        return
    zpath = OUT / "dataset.zip"
    if not zpath.exists():
        print("downloading", URL)
        with requests.get(URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            done = 0
            with open(zpath, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r{done / total:6.1%}", end="")
        print()
    if md5(zpath) != MD5:
        raise SystemExit(f"MD5 mismatch for {zpath}; delete it and download again.")
    # Meter CSVs (~7.5 GB unzipped) are read straight from the zip; extract only the
    # two small files. Pass --full to extract everything.
    import sys
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist() if "--full" in sys.argv else ["metadata.csv", "tariff_data.csv"]
        for n in names:
            z.extract(n, OUT)
    print("ready:", OUT, "(keep dataset.zip, the meters are read from it)")


if __name__ == "__main__":
    main()
