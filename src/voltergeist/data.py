"""Load the EKZ Swiss residential dataset and build the community microgrid.

Dataset: Kaiser, Kreft, González Vayá, Hug, "Dataset on residential electricity
load profiles in Switzerland", arXiv:2607.19294, Zenodo 10.5281/zenodo.21398769 (CC BY 4.0).

Layout under data/raw/ekz/ (see scripts/fetch_ekz.py):
    dataset.zip                      the Zenodo archive (meters are read from it directly)
    metadata.csv                     one row per meter (0_*, 1_*, 2_* columns)
    tariff_data.csv                  15-min prices, Rp./kWh excl. VAT
    smart_meter_data/<meter_id>.csv  optional; inside the zip otherwise. ';'-separated,
                                     15-min, UTC interval start:
        timestamp_utc, kWh_to_installation (import), kWh_to_grid (export), kvarh_*

There is no gross PV or gross load; meters record import and export only.
A household is one object (0_object_id) with all its meters (house, heat pump,
feed-in), or a single meter when no object id is given (apartments).

    python -m voltergeist.data      # print metadata summary and eligible households
"""
from __future__ import annotations

from pathlib import Path

import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

PILOT_CONTROL_COLS = ("2_wh_control", "2_hp_control", "2_ev_control")
_FALSE = {"", "none", "nan", "false", "0", "no"}


def _truthy(s: pd.Series) -> pd.Series:
    """True for set flags; NaN, None, False, 0 and 'none' count as unset."""
    text = s.astype(object).where(s.notna(), "").astype(str).str.strip().str.lower()
    return ~text.isin(_FALSE)


# ---------------------------------------------------------------- metadata
def load_metadata(raw_dir: Path = C.RAW_EKZ) -> pd.DataFrame:
    path = Path(raw_dir) / "metadata.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run scripts/fetch_ekz.py.")
    with open(path, encoding="utf-8-sig") as f:
        sep = ";" if f.readline().count(";") > 0 else ","
    meta = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    meta["0_meter_id"] = meta["0_meter_id"].astype(str)
    return meta


def select_households(meta: pd.DataFrame) -> pd.DataFrame:
    """One row per household: household_id, meters (list), max_export_kw, is_pv."""
    m = meta.copy()
    itype = m["0_installation_type"].astype(str).str.lower()
    is_home = itype.apply(lambda t: any(h in t for h in C.HOUSEHOLD_TYPES))
    excluded = itype.apply(lambda t: any(x in t for x in C.EXCLUDE_TYPES))
    m = m[~excluded]
    is_home = is_home[m.index]

    obj = m["0_object_id"] if "0_object_id" in m else pd.Series(np.nan, index=m.index)
    has_obj = obj.notna() & (obj.astype(str).str.strip() != "")
    m["household_id"] = np.where(has_obj, "obj_" + obj.astype(str), "m_" + m["0_meter_id"])

    homes = set(m.loc[is_home, "household_id"])
    m = m[m["household_id"].isin(homes)]          # object meters join their home

    bad = pd.Series(False, index=m.index)
    if C.EXCLUDE_CHANGED and "1_change" in m:
        bad |= _truthy(m["1_change"])
    if C.EXCLUDE_PILOT_CONTROL:
        for col in PILOT_CONTROL_COLS:
            if col in m:
                bad |= _truthy(m[col])
    bad_hh = set(m.loc[bad, "household_id"])
    m = m[~m["household_id"].isin(bad_hh)]

    inj = pd.to_numeric(m.get("0_max_net_injection", 0), errors="coerce").fillna(0)
    pts = pd.to_numeric(m["0_num_data_points"], errors="coerce").fillna(0) \
        if "0_num_data_points" in m else pd.Series(np.inf, index=m.index)
    hh = (m.assign(inj=inj, pts=pts)
           .groupby("household_id")
           .agg(meters=("0_meter_id", list), max_export_kw=("inj", "max"), n_points=("pts", "min"))
           .reset_index())
    hh["is_pv"] = hh["max_export_kw"] >= C.PV_MIN_EXPORT_KW
    # cheap coverage filter from metadata; household_hourly re-checks per period
    hh = hh[hh["n_points"] >= C.MIN_TOTAL_COVERAGE * C.TOTAL_POINTS].reset_index(drop=True)
    return hh


# ---------------------------------------------------------------- meter data
@lru_cache(maxsize=2)
def _zip(path: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


def load_meter(meter_id: str, raw_dir: Path = C.RAW_EKZ) -> pd.DataFrame:
    """Read one meter from smart_meter_data/ if extracted, else straight from dataset.zip."""
    cols = ["timestamp_utc", "kWh_to_installation", "kWh_to_grid"]
    path = Path(raw_dir) / "smart_meter_data" / f"{meter_id}.csv"
    if path.exists():
        df = pd.read_csv(path, sep=";", usecols=cols)
    else:
        z = _zip(str(Path(raw_dir) / "dataset.zip"))
        with z.open(f"smart_meter_data/{meter_id}.csv") as f:
            df = pd.read_csv(f, sep=";", usecols=cols)
    df.index = pd.to_datetime(df.pop("timestamp_utc"), utc=True)
    return df.rename(columns={"kWh_to_installation": "import", "kWh_to_grid": "export"})


def household_hourly(hh: pd.DataFrame, start: str, end: str,
                     raw_dir: Path = C.RAW_EKZ, cache: Path | None = None
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly import and export (kWh == average kW), hours x households, float32.

    Households below config.MIN_COVERAGE in [start, end] are dropped.
    """
    if cache and Path(cache).exists():
        both = pd.read_pickle(cache)
        return both["import"], both["export"]
    t0 = pd.Timestamp(start, tz=C.LOCAL_TZ).tz_convert("UTC")
    t1 = (pd.Timestamp(end, tz=C.LOCAL_TZ) + pd.Timedelta(days=1)).tz_convert("UTC")
    idx = pd.date_range(t0, t1, freq="1h", inclusive="left")
    expected = len(idx) * 4
    imp, exp = {}, {}
    for row in hh.itertuples():
        parts = [load_meter(mid, raw_dir).loc[t0:t1 - pd.Timedelta(minutes=15)] for mid in row.meters]
        df = pd.concat(parts).groupby(level=0).sum(min_count=1)
        if df["import"].notna().sum() < expected * C.MIN_COVERAGE:
            continue
        h = df.resample("1h").sum(min_count=1).reindex(idx)
        imp[row.household_id] = h["import"].astype("float32")
        exp[row.household_id] = h["export"].astype("float32")
    imports, exports = pd.DataFrame(imp, index=idx), pd.DataFrame(exp, index=idx)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"import": imports, "export": exports}, cache)
    return imports, exports


def split_households(eligible: list[str], pv: list[str], seed: int = C.SEED) -> dict[str, list[str]]:
    """community (PV, subset of members) / members / nonmembers / auxiliary (attacker's data)."""
    rng = np.random.default_rng(seed)
    pv = sorted(set(pv) & set(eligible))
    if len(pv) < C.COMMUNITY_SIZE:
        raise ValueError(f"Only {len(pv)} PV households, need {C.COMMUNITY_SIZE}. "
                         "Lower PV_MIN_EXPORT_KW or COMMUNITY_SIZE.")
    community = sorted(rng.choice(pv, C.COMMUNITY_SIZE, replace=False).tolist())
    rest = [h for h in rng.permutation(sorted(eligible)) if h not in community]
    n_m = C.N_MEMBERS - C.COMMUNITY_SIZE
    if len(rest) < n_m + C.N_NONMEMBERS:
        raise ValueError(f"Only {len(rest) + C.COMMUNITY_SIZE} households, need "
                         f"{C.N_MEMBERS + C.N_NONMEMBERS}. Lower N_MEMBERS / N_NONMEMBERS.")
    members = sorted(community + list(rest[:n_m]))
    nonmembers = sorted(rest[n_m:n_m + C.N_NONMEMBERS])
    auxiliary = sorted(rest[n_m + C.N_NONMEMBERS:])
    return {"community": community, "members": members,
            "nonmembers": nonmembers, "auxiliary": auxiliary}


def community_hourly(imports: pd.DataFrame, exports: pd.DataFrame,
                     community: list[str]) -> pd.DataFrame:
    """Community import and export in kW (sum over households, per hour)."""
    return pd.DataFrame({"import_kw": imports[community].sum(axis=1, min_count=1),
                         "export_kw": exports[community].sum(axis=1, min_count=1)})


# ---------------------------------------------------------------- prices
def load_tariff(raw_dir: Path = C.RAW_EKZ) -> pd.DataFrame:
    """Hourly decision price in Rp./kWh: energy tariff + dynamic grid tariff."""
    t = pd.read_csv(Path(raw_dir) / "tariff_data.csv", sep=None, engine="python")
    t.index = pd.to_datetime(t.pop("timestamp_utc"), utc=True)
    grid = t[C.GRID_PRICE_COL].fillna(t[C.GRID_PRICE_FALLBACK]) if C.GRID_PRICE_COL in t \
        else t[C.GRID_PRICE_FALLBACK]
    price = (t[C.ENERGY_PRICE_COL] + grid).rename("price_rp_kwh")
    # Raw EKZ tariffs have at most 2 decimals, so 4-step hourly means are exact to 4 decimals;
    # rounding avoids IEEE-754 tie flips at the median across pandas/numpy versions.
    return price.resample("1h").mean().round(4).to_frame()


# ---------------------------------------------------------------- checks
def check_alignment(community: pd.DataFrame) -> pd.Series:
    """Export-weighted mean local hour per month. Zurich's solar noon is ~12:30 CET /
    ~13:30 CEST, so expect ~13 in winter and ~14 in summer; a constant offset of
    several hours means the UTC handling is wrong."""
    e = community["export_kw"].clip(lower=0).fillna(0)
    local = e.index.tz_convert(C.LOCAL_TZ)
    hour = local.hour + 0.5
    w = pd.DataFrame({"w": e.values, "wh": e.values * hour}, index=local)
    m = w.resample("MS").sum()
    return (m["wh"] / m["w"]).rename("export_centroid_hour")


def merge_study(community: pd.DataFrame, prices: pd.DataFrame,
                start=C.STUDY_START, end=C.STUDY_END) -> pd.DataFrame:
    t0 = pd.Timestamp(start, tz=C.LOCAL_TZ)
    t1 = pd.Timestamp(end, tz=C.LOCAL_TZ) + pd.Timedelta(days=1)
    df = community.join(prices, how="inner")
    return df[(df.index >= t0) & (df.index < t1)].dropna()


# ---------------------------------------------------------------- CLI
def main() -> None:
    meta = load_metadata()
    print(f"{len(meta)} meters in metadata.csv\n")
    print("0_installation_type:\n", meta["0_installation_type"].value_counts().to_string(), "\n")
    print("0_object_type:\n", meta["0_object_type"].value_counts().to_string(), "\n")
    hh = select_households(meta)
    print(f"eligible households: {len(hh)}  |  PV (max export >= {C.PV_MIN_EXPORT_KW} kW): "
          f"{int(hh.is_pv.sum())}")
    print("meters per household:", hh.meters.str.len().value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
