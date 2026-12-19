# Data

Raw data is not committed. Fetch it into `data/raw/` as below.

## Ausgrid Solar Home Electricity Data (CC BY)

1. Open https://www.ausgrid.com.au/Industry/Our-Research/Data-to-share/Solar-home-electricity-data
2. Download the three half-hour data files for 1 Jul 2010 – 30 Jun 2011, 2011–12 and 2012–13.
3. Unzip the CSVs into `data/raw/ausgrid/`.

Cite: E. L. Ratnam, S. R. Weller, C. M. Kellett, A. T. Murray, "Residential load and rooftop PV generation: an Australian distribution network dataset," *International Journal of Sustainable Energy* 36(8), 2017. DOI: 10.1080/14786451.2015.1100196.

## AEMO aggregated price and demand (NSW1)

```bash
python scripts/fetch_aemo.py
```

Saves `PRICE_AND_DEMAND_YYYYMM_NSW1.csv` for Jul 2010 – Jun 2013 into `data/raw/aemo/`.

## Handling rules

- Do not commit raw or per-household processed data.
- Do not use the postcode field and do not link households to any outside source.
- Publish only aggregated results.
