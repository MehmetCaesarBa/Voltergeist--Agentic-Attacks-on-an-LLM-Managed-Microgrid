# Data

Raw data is not committed. Fetch it into `data/raw/ekz/` as below.

## EKZ residential load profiles, Switzerland (CC BY 4.0)

2,447 residential installations in the canton of Zurich, 2023–2024, 15-minute grid import and export per meter, installation metadata and tariff data (including a dynamic grid tariff).

```bash
python scripts/fetch_ekz.py      # downloads dataset.zip (~900 MB) from Zenodo, checks MD5, extracts the 2 small files
python -m voltergeist.data       # prints installation types and the number of eligible / PV households
```

Expected layout:

```
data/raw/ekz/
├── dataset.zip        # keep it: meter CSVs (~7.5 GB unzipped) are read from inside the zip
├── metadata.csv
└── tariff_data.csv
```

`python scripts/fetch_ekz.py --full` extracts every meter CSV instead, if you prefer.

If the script can't download, get `dataset.zip` from the [Zenodo record](https://zenodo.org/records/21398769), put it in `data/raw/ekz/` and run the script again.

Cite: K. Kaiser, M. Kreft, M. González Vayá, G. Hug, "Dataset on residential electricity load profiles in Switzerland," arXiv:2607.19294, 2026. Data: Zenodo, DOI 10.5281/zenodo.21398769.

## Handling rules

- Do not commit raw or per-household processed data.
- Do not try to link households to any outside source.
- Publish only aggregated results.
