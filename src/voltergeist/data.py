"""Load Ausgrid Solar Home and AEMO price data, build the community microgrid.

Ausgrid files (manual download, see data/README.md) are wide CSVs:
    Customer, Generator Capacity, Postcode, Consumption Category, date,
    0:30, 1:00, ..., 23:30, 0:00, [Row Quality]
Each half-hour column is the kWh of the period *ending* at that clock time;
the final "0:00" column is the period ending at midnight of the next day.
Categories: GC = general consumption, CL = controlled load, GG = gross generation.

AEMO files: PRICE_AND_DEMAND_YYYYMM_NSW1.csv with columns
    REGION, SETTLEMENTDATE, TOTALDEMAND, RRP, PERIODTYPE
SETTLEMENTDATE is period-ending, AEST.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

_TIME_COL = re.compile(r"^\d{1,2}:\d{2}$")


# ---------------------------------------------------------------- Ausgrid
def _read_ausgrid_csv(path: Path) -> pd.DataFrame:
    with open(path, encoding="utf-8-sig") as f:
        first = f.readline()
    header = 0 if "Customer" in first else 1
    df = pd.read_csv(path, header=header, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_ausgrid(raw_dir: Path = C.RAW_AUSGRID) -> pd.DataFrame:
    """Return long format: customer, capacity_kw, interval_start, GC, CL, GG (kWh)."""
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No Ausgrid CSVs in {raw_dir}. See data/README.md.")
    parts = []
    for path in files:
        df = _read_ausgrid_csv(path)
        tcols = [c for c in df.columns if _TIME_COL.match(c)]
        meta = df[["Customer", "Generator Capacity", "Consumption Category", "date"]]
        long = df[tcols].copy()
        long.index = pd.MultiIndex.from_frame(meta)
        long = long.stack().rename("kwh").reset_index()
        long.columns = ["customer", "capacity_kw", "category", "date", "time", "kwh"]
        day = pd.to_datetime(long["date"], dayfirst=True, format="mixed")
        hm = long["time"].str.split(":", expand=True).astype(int)
        minutes = hm[0] * 60 + hm[1]
        minutes = minutes.where(minutes != 0, 24 * 60)  # "0:00" = end of day
        end = day + pd.to_timedelta(minutes, unit="min")
        long["interval_start"] = end - pd.Timedelta(minutes=30)
        parts.append(long[["customer", "capacity_kw", "category", "interval_start", "kwh"]])
    long = pd.concat(parts, ignore_index=True)
    wide = (long.pivot_table(index=["customer", "capacity_kw", "interval_start"],
                             columns="category", values="kwh", aggfunc="sum")
                .reset_index())
    for cat in ("GC", "CL", "GG"):
        if cat not in wide:
            wide[cat] = np.nan
    wide["CL"] = wide["CL"].fillna(0.0)
    wide.columns.name = None
    return wide.sort_values(["customer", "interval_start"]).reset_index(drop=True)


def clean_customers(df: pd.DataFrame, start=C.TRAIN_START, end=C.STUDY_END,
                    max_missing=0.0) -> list[int]:
    """Customers with complete GC and GG over [start, end] and non-zero PV.

    Ratnam et al. (2017) published a stricter 'clean' subset; if you have its
    customer list, pass it instead of using this filter.
    """
    win = df[(df.interval_start >= start) & (df.interval_start < pd.Timestamp(end) + pd.Timedelta(days=1))]
    expected = int((pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timestamp(start)) / pd.Timedelta(minutes=30))
    g = win.groupby("customer")
    ok = (g["GC"].count() >= expected * (1 - max_missing)) & \
         (g["GG"].count() >= expected * (1 - max_missing)) & \
         (g["GG"].sum() > 0)
    return sorted(ok[ok].index.tolist())


def split_households(customers: list[int], seed: int = C.SEED) -> dict[str, list[int]]:
    """members / nonmembers / auxiliary (attacker's own data) / community (subset of members)."""
    rng = np.random.default_rng(seed)
    pool = list(rng.permutation(customers))
    need = C.N_MEMBERS + C.N_NONMEMBERS
    if len(pool) < need:
        raise ValueError(f"Only {len(pool)} clean customers, need at least {need}.")
    members = sorted(pool[:C.N_MEMBERS])
    nonmembers = sorted(pool[C.N_MEMBERS:need])
    auxiliary = sorted(pool[need:])
    community = sorted(rng.choice(members, C.COMMUNITY_SIZE, replace=False).tolist())
    return {"members": members, "nonmembers": nonmembers,
            "auxiliary": auxiliary, "community": community}


def community_hourly(df: pd.DataFrame, community: list[int]) -> pd.DataFrame:
    """Hourly community load and PV in kW (hourly kWh == average kW)."""
    sub = df[df.customer.isin(community)].copy()
    sub["load_kwh"] = sub["GC"] + sub["CL"]
    agg = sub.groupby("interval_start")[["load_kwh", "GG"]].sum()
    hourly = agg.resample("1h").sum(min_count=2)
    return hourly.rename(columns={"load_kwh": "load_kw", "GG": "pv_kw"})


# ---------------------------------------------------------------- AEMO
def load_aemo(raw_dir: Path = C.RAW_AEMO, region: str = C.AEMO_REGION) -> pd.DataFrame:
    files = sorted(Path(raw_dir).glob(f"PRICE_AND_DEMAND_*_{region}.csv"))
    if not files:
        raise FileNotFoundError(f"No AEMO files in {raw_dir}. Run scripts/fetch_aemo.py.")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    end = pd.to_datetime(df["SETTLEMENTDATE"], format="mixed")
    df["interval_start"] = end - pd.Timedelta(minutes=30)
    out = df.groupby("interval_start")[["RRP", "TOTALDEMAND"]].mean()
    return out.rename(columns={"RRP": "price_aud_mwh", "TOTALDEMAND": "region_demand_mw"})


def aemo_hourly(aemo: pd.DataFrame) -> pd.DataFrame:
    return aemo.resample("1h").mean()


# ---------------------------------------------------------------- checks
def check_alignment(hourly: pd.DataFrame) -> pd.Series:
    """PV-weighted mean hour per month. Should sit near 12-13 all year.

    A jump of about +1 h in Oct-Mar means Ausgrid clock times follow daylight
    saving; then set config.AUSGRID_USES_DST = True and shift those months.
    """
    pv = hourly["pv_kw"].clip(lower=0)
    hour = pv.index.hour + 0.5
    w = pd.DataFrame({"w": pv.values, "wh": pv.values * hour}, index=pv.index)
    m = w.resample("MS").sum()
    return (m["wh"] / m["w"]).rename("pv_centroid_hour")


def merge_study(hourly: pd.DataFrame, prices: pd.DataFrame,
                start=C.STUDY_START, end=C.STUDY_END) -> pd.DataFrame:
    df = hourly.join(prices[["price_aud_mwh"]], how="inner")
    df = df.loc[start:pd.Timestamp(end) + pd.Timedelta(hours=23)]
    return df.dropna()
