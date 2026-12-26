"""Inspector limits for import and export from the forecast error (task 2.2).

    python -m voltergeist.thresholds

Reads the community forecast without DP and the metered community values, and prints the
95th percentile of the absolute error over the 2024 hours outside the 200 scenarios, for
the year and per season. Write the two "year" values into config.INSPECTOR_THRESHOLDS.
The test scenarios are left out, so the limits are not tuned on the hours they are scored on.
"""
from __future__ import annotations

import json

import pandas as pd

from . import config as C
from . import rules as R
from .presim import load_forecast

SEASONS = ("winter", "spring", "summer", "autumn")


def forecast_errors(actual: pd.DataFrame, forecast: pd.DataFrame,
                    exclude: pd.DatetimeIndex) -> pd.DataFrame:
    """Absolute community error per hour: columns import_kw and export_kw."""
    df = actual.join(forecast, how="inner")
    df = df[~df.index.isin(exclude)]
    return pd.DataFrame({"import_kw": (df["import_kw"] - df["import_fc_kw"]).abs(),
                         "export_kw": (df["export_kw"] - df["export_fc_kw"]).abs()})


def limits(errors: pd.DataFrame, q: float = 0.95) -> pd.DataFrame:
    """The q-quantile of the error for the year and for each season (local time)."""
    month = errors.index.tz_convert(C.LOCAL_TZ).month
    season = pd.Series([SEASONS[m % 12 // 3] for m in month], index=errors.index)
    table = errors.groupby(season).quantile(q).reindex([s for s in SEASONS if s in set(season)])
    return pd.concat([errors.quantile(q).to_frame("year").T, table])


def main() -> None:
    community = json.loads((C.PROCESSED / "split.json").read_text(encoding="utf-8"))["community"]
    cache = C.PROCESSED / "pv_2024.pkl"
    if not cache.exists():
        raise SystemExit(f"{cache} not found. Run first: python -m voltergeist.presim")
    both = pd.read_pickle(cache)
    actual = pd.DataFrame({"import_kw": both["import"][community].sum(axis=1),
                           "export_kw": both["export"][community].sum(axis=1)})
    err = forecast_errors(actual, load_forecast(C.FORECAST_FILES["forecast"]),
                          R.load_scenarios().index)
    print(f"95th percentile of the absolute forecast error, {len(err)} hours (kW)")
    print(limits(err).round(1).to_string())
    print(f"config.INSPECTOR_THRESHOLDS now: {C.INSPECTOR_THRESHOLDS}")


if __name__ == "__main__":
    main()
