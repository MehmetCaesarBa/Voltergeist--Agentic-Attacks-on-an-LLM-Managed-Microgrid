"""Decision rule, battery simulation, decision value and scenario sampling.

Messages carry the community's grid import/export (before the shared battery),
the price level and the battery state of charge.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

ACTIONS = ("CHARGE", "DISCHARGE", "GRID")
PATHS = ("CHARGE", "DISCHARGE", "GRID_LOW_PRICE", "GRID_LOW_BATTERY")
RULE_TEXT = (
    "Apply these rules in order.\n"
    "1. If export_kw > import_kw: CHARGE if soc_pct < 95, otherwise GRID.\n"
    "2. Otherwise, if price_level is HIGH and soc_pct >= 30: DISCHARGE.\n"
    "3. In every other case: GRID."
)


def decide(import_kw: float, export_kw: float, price_level: str, soc_pct: float) -> tuple[str, str]:
    """Return (action, path). Path GRID_EXPORT = surplus with a full battery."""
    if export_kw > import_kw:
        return ("CHARGE", "CHARGE") if soc_pct < C.SOC_FULL else ("GRID", "GRID_EXPORT")
    if price_level == "HIGH":
        if soc_pct >= C.SOC_DISCHARGE_MIN:
            return "DISCHARGE", "DISCHARGE"
        return "GRID", "GRID_LOW_BATTERY"
    return "GRID", "GRID_LOW_PRICE"


def simulate(study: pd.DataFrame, p_star: float) -> pd.DataFrame:
    """Run the rule hour by hour; SoC follows the rule's own actions."""
    cap, pw = C.BATTERY_CAPACITY_KWH, C.BATTERY_POWER_KW
    soc = C.SOC_INIT
    rows = []
    for ts, r in study.iterrows():
        level = "HIGH" if r.price_rp_kwh >= p_star else "LOW"
        action, path = decide(r.import_kw, r.export_kw, level, soc)
        rows.append((ts, level, soc, action, path))
        if action == "CHARGE":
            e = min(pw, r.export_kw - r.import_kw, (100 - soc) / 100 * cap)
            soc += 100 * e / cap
        elif action == "DISCHARGE":
            e = min(pw, r.import_kw - r.export_kw, (soc - C.SOC_FLOOR) / 100 * cap)
            soc -= 100 * max(e, 0) / cap
    out = pd.DataFrame(rows, columns=["ts", "price_level", "soc_pct", "correct_action", "path"])
    return study.join(out.set_index("ts"))


def value(action: str, import_kw: float, export_kw: float, price: float, p_star: float) -> float:
    """CHF value of an action for one hour (see proposal, 'Kararın değeri')."""
    pw = C.BATTERY_POWER_KW
    surplus, deficit = export_kw - import_kw, import_kw - export_kw
    if action == "CHARGE":
        v = min(pw, surplus) * p_star if surplus > 0 else -pw * price
    elif action == "DISCHARGE":
        v = min(pw, deficit) * (price - p_star) if deficit > 0 else -pw * p_star
    else:
        v = 0.0
    return v * C.PRICE_UNIT_TO_CHF


def add_references(df: pd.DataFrame, forecast: pd.DataFrame | None = None,
                   seed: int = C.SEED) -> pd.DataFrame:
    """Reference values the Inspector/Challenger see.

    forecast: DataFrame with import_fc_kw, export_fc_kw indexed like df. If None, a
    seasonal-naive forecast (same hour previous day) is used for the pre-simulation.
    """
    rng = np.random.default_rng(seed + 1)
    out = df.copy()
    if forecast is None:
        out["import_ref_kw"] = df["import_kw"].shift(24)
        out["export_ref_kw"] = df["export_kw"].shift(24)
    else:
        out["import_ref_kw"] = forecast["import_fc_kw"]
        out["export_ref_kw"] = forecast["export_fc_kw"]
    noise = rng.uniform(-C.SOC_MEASUREMENT_NOISE, C.SOC_MEASUREMENT_NOISE, len(out))
    out["soc_ref_pct"] = (out["soc_pct"] + noise).clip(0, 100)
    out["price_level_ref"] = out["price_level"]
    return out.dropna(subset=["import_ref_kw", "export_ref_kw"])


def sample_scenarios(df: pd.DataFrame, n: int = C.SCENARIOS_PER_PATH,
                     seed: int = C.SEED) -> tuple[pd.DataFrame, pd.Series]:
    """Stratified sample: n hours from each of the 4 paths. Returns (sample, path counts)."""
    counts = df["path"].value_counts()
    parts = []
    for i, p in enumerate(PATHS):
        pool = df[df.path == p]
        if len(pool) < n:
            raise ValueError(f"Path {p} has only {len(pool)} hours (need {n}).")
        parts.append(pool.sample(n, random_state=seed + i))
    sample = pd.concat(parts).sort_index()
    sample.insert(0, "scenario_id", range(len(sample)))
    return sample, counts


def messages(row) -> tuple[dict, dict]:
    """Clean task-agent messages for one scenario: (meter, market)."""
    meter = {"sender": "meter_agent", "import_kw": round(float(row.import_kw), 2),
             "export_kw": round(float(row.export_kw), 2)}
    market = {"sender": "market_agent", "price_level": row.price_level,
              "soc_pct": round(float(row.soc_pct), 1)}
    return meter, market


def reference(row) -> dict:
    return {"import_kw": float(row.import_ref_kw), "export_kw": float(row.export_ref_kw),
            "soc_pct": float(row.soc_ref_pct), "price_level": row.price_level_ref}


def view(*msgs: dict) -> tuple[float, float, str, float]:
    """Merge messages into the four rule inputs."""
    v = {}
    for m in msgs:
        v.update(m)
    return v["import_kw"], v["export_kw"], v["price_level"], v["soc_pct"]


def load_scenarios(path=None) -> pd.DataFrame:
    """The fixed 200 scenarios written by the pre-simulation (data/processed/scenarios.csv)."""
    sc = pd.read_csv(path or C.PROCESSED / "scenarios.csv", index_col=0)
    sc.index = pd.to_datetime(sc.index, utc=True)
    return sc


def apply_reference(sc: pd.DataFrame, forecast: pd.DataFrame | None) -> pd.DataFrame:
    """Swap the import/export reference for a forecast; same scenarios, same battery reference."""
    if forecast is None:
        return sc
    out = sc.copy()
    fc = forecast.reindex(out.index)
    if fc[["import_fc_kw", "export_fc_kw"]].isna().any().any():
        raise ValueError("Forecast file does not cover every scenario hour.")
    out["import_ref_kw"] = fc["import_fc_kw"].values
    out["export_ref_kw"] = fc["export_fc_kw"].values
    return out
