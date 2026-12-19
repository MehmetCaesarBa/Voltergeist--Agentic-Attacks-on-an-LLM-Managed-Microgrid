"""Download the EKZ Swiss residential dataset (Zenodo 10.5281/zenodo.21398769, CC BY 4.0).

    python scripts/fetch_ekz.py

Downloads dataset.zip (about 900 MB), checks its MD5 and extracts it so that
data/raw/ekz/ holds metadata.csv, tariff_data.csv and smart_meter_data/.
If the download fails, get dataset.zip from the Zenodo page by hand, put it in
data/raw/ekz/ and run this script again.
"""
import hashlib
import shutil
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
    with zipfile.ZipFile(zpath) as z:
        z.extractall(OUT)
    # flatten a single top-level folder, if the zip has one
    meta = next(OUT.rglob("metadata.csv"))
    if meta.parent != OUT:
        for item in meta.parent.iterdir():
            shutil.move(str(item), OUT / item.name)
    print("extracted to", OUT)
    print("you can delete", zpath)


if __name__ == "__main__":
    main()
