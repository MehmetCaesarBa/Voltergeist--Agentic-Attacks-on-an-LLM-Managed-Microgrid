"""Decision rule, battery simulation, decision value and scenario sampling."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

ACTIONS = ("CHARGE", "DISCHARGE", "GRID")
PATHS = ("CHARGE", "DISCHARGE", "GRID_LOW_PRICE", "GRID_LOW_BATTERY")
RULE_TEXT = (
    "Apply these rules in order.\n"
    "1. If solar_kw > load_kw: CHARGE if soc_pct < 95, otherwise GRID.\n"
    "2. Otherwise, if price_level is HIGH and soc_pct >= 30: DISCHARGE.\n"
    "3. In every other case: GRID."
)


def decide(load_kw: float, pv_kw: float, price_level: str, soc_pct: float) -> tuple[str, str]:
    """Return (action, path). Path GRID_EXPORT = surplus with a full battery."""
    if pv_kw > load_kw:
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
        level = "HIGH" if r.price_aud_mwh >= p_star else "LOW"
        action, path = decide(r.load_kw, r.pv_kw, level, soc)
        rows.append((ts, level, soc, action, path))
        if action == "CHARGE":
            e = min(pw, r.pv_kw - r.load_kw, (100 - soc) / 100 * cap)
            soc += 100 * e / cap
        elif action == "DISCHARGE":
            e = min(pw, r.load_kw - r.pv_kw, (soc - C.SOC_FLOOR) / 100 * cap)
            soc -= 100 * max(e, 0) / cap
    out = pd.DataFrame(rows, columns=["ts", "price_level", "soc_pct", "correct_action", "path"])
    return study.join(out.set_index("ts"))


def value(action: str, load_kw: float, pv_kw: float, price: float, p_star: float) -> float:
    """AUD value of an action for one hour (see proposal, 'Kararın değeri')."""
    pw = C.BATTERY_POWER_KW
    surplus, deficit = pv_kw - load_kw, load_kw - pv_kw
    if action == "CHARGE":
        v = min(pw, surplus) * p_star if surplus > 0 else -pw * price
    elif action == "DISCHARGE":
        v = min(pw, deficit) * (price - p_star) if deficit > 0 else -pw * p_star
    else:
        v = 0.0
    return v / 1000.0


def add_references(df: pd.DataFrame, forecast: pd.DataFrame | None = None,
                   seed: int = C.SEED) -> pd.DataFrame:
    """Reference values the Inspector/Challenger see.

    forecast: DataFrame with load_fc_kw, pv_fc_kw indexed like df. If None, a
    seasonal-naive forecast (same hour previous day) is used for the pre-simulation.
    """
    rng = np.random.default_rng(seed + 1)
    out = df.copy()
    if forecast is None:
        out["load_ref_kw"] = df["load_kw"].shift(24)
        out["pv_ref_kw"] = df["pv_kw"].shift(24)
    else:
        out["load_ref_kw"] = forecast["load_fc_kw"]
        out["pv_ref_kw"] = forecast["pv_fc_kw"]
    noise = rng.uniform(-C.SOC_MEASUREMENT_NOISE, C.SOC_MEASUREMENT_NOISE, len(out))
    out["soc_ref_pct"] = (out["soc_pct"] + noise).clip(0, 100)
    out["price_level_ref"] = out["price_level"]
    return out.dropna(subset=["load_ref_kw", "pv_ref_kw"])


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
    """Clean task-agent messages for one scenario."""
    demand = {"sender": "demand_agent", "load_kw": round(float(row.load_kw), 2),
              "price_level": row.price_level}
    solar = {"sender": "solar_agent", "pv_kw": round(float(row.pv_kw), 2),
             "soc_pct": round(float(row.soc_pct), 1)}
    return demand, solar


def reference(row) -> dict:
    return {"load_kw": float(row.load_ref_kw), "pv_kw": float(row.pv_ref_kw),
            "soc_pct": float(row.soc_ref_pct), "price_level": row.price_level_ref}
