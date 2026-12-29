"""Energy review of the simulation choices and seasonal check of the Inspector thresholds.

Person 3, tasks 3.1 and 3.4. This script only reads the voltergeist package: it imports
the existing functions and never edits them. Parameter variations (battery size, PV rule,
exclusions) are applied to voltergeist.config in memory and undone afterwards.

    python analysis/energy_review.py                       # reference: same hour yesterday
    python analysis/energy_review.py --reference forecast  # once forecaster.py has written its CSV

Needs data/raw/ekz (python scripts/fetch_ekz.py). Uses data/processed/scenarios.csv from
`python -m voltergeist.presim` when it exists, to leave the 200 scenarios out of the
threshold check (the population task 2.2 uses). The check tries the limits against AutoInject
and against the attacker who knows them (attack.OracleAdaptiveInject).

Writes season-level tables to analysis/output/ and figures to docs/figures/energy_review/.
Only community or season aggregates are written, never per-household series.
These are review runs. Official numbers come from the run log.
"""
from __future__ import annotations

import argparse
import contextlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from voltergeist import config as C
from voltergeist import data as D
from voltergeist import presim as P
from voltergeist import rules as R
from voltergeist.attack import AutoInject, OracleAdaptiveInject
from voltergeist.defense import ThresholdInspector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "output"
FIG = ROOT / "docs" / "figures" / "energy_review"

SEASONS = ("Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Autumn (SON)")
ALL_PATHS = (*R.PATHS, "GRID_EXPORT")
# Hours per path printed in the design document (pre-simulation of 21 Dec 2026).
DESIGN_DOC_PATHS = {"CHARGE": 902, "DISCHARGE": 938, "GRID_LOW_PRICE": 2721,
                    "GRID_LOW_BATTERY": 2836, "GRID_EXPORT": 1363}
TIE_EPS = 1e-9                 # prices this close to the median count as equal to it
NIGHT_HOURS = (23, 0, 1, 2, 3)  # local hours with no sun in any month in Zurich
CAPACITIES_KWH = (50.0, 100.0, 200.0, 400.0)
POWERS_KW = (25.0, 50.0, 100.0)
PV_THRESHOLDS_KW = (0.1, 0.5, 1.0, 2.0, 3.0, 5.0)


# ---------------------------------------------------------------- helpers
@contextlib.contextmanager
def patched(**values):
    """Temporarily set attributes of voltergeist.config (in this process only)."""
    old = {k: getattr(C, k) for k in values}
    try:
        for k, v in values.items():
            setattr(C, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(C, k, v)


def local(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.tz_convert(C.LOCAL_TZ)


def season(index: pd.DatetimeIndex) -> pd.Series:
    """Meteorological season of each hour, in Europe/Zurich local time."""
    month = np.asarray(local(index).month)
    labels = np.select([np.isin(month, (12, 1, 2)), np.isin(month, (3, 4, 5)),
                        np.isin(month, (6, 7, 8))], SEASONS[:3], default=SEASONS[3])
    return pd.Series(pd.Categorical(labels, categories=SEASONS, ordered=True),
                     index=index, name="season")


def with_year(table: pd.DataFrame, year_row: dict) -> pd.DataFrame:
    """Append a 'Year' row to a per-season table."""
    return pd.concat([table, pd.DataFrame([year_row], index=["Year"])])


def save(table: pd.DataFrame, name: str, index: bool = True) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / name, index=index, float_format="%.4f")


def show(title: str, table: pd.DataFrame, decimals: int = 2) -> None:
    print(f"\n=== {title} ===")
    print(table.round(decimals).to_string())


# ---------------------------------------------------------------- base data
def load_base():
    """The same chain as presim.build_scenarios, kept for every 2024 hour."""
    meta = D.load_metadata()
    hh = D.select_households(meta)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    imports, exports = D.household_hourly(hh[hh.is_pv], C.STUDY_START, C.STUDY_END,
                                          cache=C.PROCESSED / "pv_2024.pkl")
    split = D.split_households(hh["household_id"].tolist(), list(imports.columns))
    community = D.community_hourly(imports, exports, split["community"])
    study = D.merge_study(community, D.load_tariff())
    p_star = float(study["price_rp_kwh"].median())
    return meta, hh, imports, exports, split, study, p_star


# ---------------------------------------------------------------- battery
def simulate_flows(study: pd.DataFrame, p_star: float, policy: str = "rule") -> pd.DataFrame:
    """rules.simulate again, also keeping the energy moved in each hour.

    policy "rule"             : the project rule (discharge only when the price is HIGH).
    policy "self_consumption" : discharge on every deficit while the battery is at least
                                SOC_DISCHARGE_MIN full, whatever the price. This is how a
                                battery run for self-consumption behaves.
    """
    cap, pw = C.BATTERY_CAPACITY_KWH, C.BATTERY_POWER_KW
    soc = C.SOC_INIT
    rows = []
    for imp, exp, price in zip(study["import_kw"].to_numpy(), study["export_kw"].to_numpy(),
                               study["price_rp_kwh"].to_numpy()):
        level = "HIGH" if price >= p_star else "LOW"
        action, path = R.decide(imp, exp, "HIGH" if policy == "self_consumption" else level, soc)
        charged = discharged = 0.0
        soc_now = soc
        if action == "CHARGE":
            charged = min(pw, exp - imp, (100 - soc) / 100 * cap)
            soc += 100 * charged / cap
        elif action == "DISCHARGE":
            discharged = max(min(pw, imp - exp, (soc - C.SOC_FLOOR) / 100 * cap), 0)
            soc -= 100 * discharged / cap
        rows.append((level, soc_now, action, path, charged, discharged))
    return pd.DataFrame(rows, index=study.index, columns=[
        "price_level", "soc_pct", "action", "path", "charged_kwh", "discharged_kwh"])


def check_against_package(study: pd.DataFrame, p_star: float) -> None:
    """simulate_flows must give exactly the state of charge and actions of rules.simulate."""
    ours, theirs = simulate_flows(study, p_star), R.simulate(study, p_star)
    assert np.allclose(ours["soc_pct"], theirs["soc_pct"], atol=1e-9), "state of charge differs"
    assert (ours["action"] == theirs["correct_action"]).all(), "actions differ"
    assert (ours["path"] == theirs["path"]).all(), "paths differ"


def path_counts(flows: pd.DataFrame) -> dict:
    """Hours per path, counted like the design document (hours that have a day-before reference)."""
    counts = flows["path"].iloc[24:].value_counts()
    return {p: int(counts.get(p, 0)) for p in ALL_PATHS}


def battery_metrics(study: pd.DataFrame, flows: pd.DataFrame) -> dict:
    cap, pw = C.BATTERY_CAPACITY_KWH, C.BATTERY_POWER_KW
    net = study["export_kw"] - study["import_kw"]
    surplus, deficit = net.clip(lower=0), (-net).clip(lower=0)
    charge_hours = flows["action"] == "CHARGE"
    return {
        "capacity_kwh": cap, "power_kw": pw, **path_counts(flows),
        "cycles_per_year": flows["discharged_kwh"].sum() / cap,
        "surplus_stored_share": flows["charged_kwh"].sum() / surplus.sum(),
        "deficit_served_share": flows["discharged_kwh"].sum() / deficit.sum(),
        "hours_full_share": float((flows["soc_pct"] >= C.SOC_FULL).mean()),
        "hours_below_30_share": float((flows["soc_pct"] < C.SOC_DISCHARGE_MIN).mean()),
        "charge_hours_power_limited_share": float((surplus[charge_hours] > pw).mean()),
    }


def community_by_season(study: pd.DataFrame) -> pd.DataFrame:
    net = study["export_kw"] - study["import_kw"]
    df = pd.DataFrame({"import_kw": study["import_kw"], "export_kw": study["export_kw"],
                       "surplus_kwh": net.clip(lower=0), "deficit_kwh": (-net).clip(lower=0),
                       "surplus_hour": net > 0, "season": season(study.index),
                       "day": local(study.index).date})

    def block(g: pd.DataFrame) -> dict:
        daily = g.groupby("day")[["surplus_kwh", "deficit_kwh"]].sum()
        return {"hours": len(g), "mean_import_kw": g["import_kw"].mean(),
                "mean_export_kw": g["export_kw"].mean(), "peak_import_kw": g["import_kw"].max(),
                "peak_export_kw": g["export_kw"].max(),
                "peak_surplus_kw": g["surplus_kwh"].max(), "peak_deficit_kw": g["deficit_kwh"].max(),
                "surplus_hours_share": g["surplus_hour"].mean(),
                "surplus_kwh_per_day": daily["surplus_kwh"].mean(),
                "surplus_kwh_per_day_p90": daily["surplus_kwh"].quantile(0.9),
                "deficit_kwh_per_day": daily["deficit_kwh"].mean()}

    rows = {s: block(g) for s, g in df.groupby("season", observed=True)}
    return with_year(pd.DataFrame(rows).T, block(df))


def battery_by_season(study: pd.DataFrame, flows: pd.DataFrame) -> pd.DataFrame:
    net = study["export_kw"] - study["import_kw"]
    df = flows.assign(surplus_kwh=net.clip(lower=0), deficit_kwh=(-net).clip(lower=0),
                      season=season(study.index))

    def block(g: pd.DataFrame) -> dict:
        days = len(g) / 24
        return {"mean_soc_pct": g["soc_pct"].mean(),
                "hours_full_share": (g["soc_pct"] >= C.SOC_FULL).mean(),
                "hours_below_30_share": (g["soc_pct"] < C.SOC_DISCHARGE_MIN).mean(),
                "charged_kwh_per_day": g["charged_kwh"].sum() / days,
                "discharged_kwh_per_day": g["discharged_kwh"].sum() / days,
                "surplus_stored_share": g["charged_kwh"].sum() / g["surplus_kwh"].sum(),
                "deficit_served_share": g["discharged_kwh"].sum() / g["deficit_kwh"].sum(),
                "charge_hours": int((g["action"] == "CHARGE").sum()),
                "discharge_hours": int((g["action"] == "DISCHARGE").sum())}

    rows = {s: block(g) for s, g in df.groupby("season", observed=True)}
    return with_year(pd.DataFrame(rows).T, block(df))


def battery_sensitivity(study: pd.DataFrame, p_star: float) -> pd.DataFrame:
    rows = []
    for cap, pw in itertools.product(CAPACITIES_KWH, POWERS_KW):
        with patched(BATTERY_CAPACITY_KWH=cap, BATTERY_POWER_KW=pw):
            check_against_package(study, p_star)
            for policy in ("rule", "self_consumption"):
                flows = simulate_flows(study, p_star, policy)
                rows.append({"policy": policy, **battery_metrics(study, flows)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- price
def price_review(study: pd.DataFrame, p_star: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    price = study["price_rp_kwh"]
    loc = local(study.index)
    df = pd.DataFrame({"price": price, "high": price >= p_star, "season": season(study.index),
                       "hour": loc.hour, "workday": loc.day_of_week < 5})

    def block(g: pd.DataFrame) -> dict:
        return {"hours": len(g), "mean_price": g["price"].mean(), "high_share": g["high"].mean(),
                "mean_price_high": g.loc[g["high"], "price"].mean(),
                "mean_price_low": g.loc[~g["high"], "price"].mean()}

    by_season = with_year(pd.DataFrame({s: block(g) for s, g in
                                        df.groupby("season", observed=True)}).T, block(df))
    by_hour = df.pivot_table(index="hour", columns="season", values="high",
                             aggfunc="mean", observed=True)
    by_hour["Year"] = df.groupby("hour")["high"].mean()

    raw = pd.read_csv(C.RAW_EKZ / "tariff_data.csv", sep=None, engine="python")
    raw.index = pd.to_datetime(raw.pop("timestamp_utc"), utc=True)
    raw = raw[(raw.index >= study.index[0]) & (raw.index <= study.index[-1] + pd.Timedelta(minutes=45))]
    ties = int((np.abs(price - p_star) <= TIE_EPS).sum())
    facts = {
        "p_star": p_star, "price_min": float(price.min()), "price_max": float(price.max()),
        "distinct_hourly_prices": int(price.round(6).nunique()),
        "high_share": float(df["high"].mean()),
        "high_share_workday": float(df.loc[df["workday"], "high"].mean()),
        "high_share_weekend": float(df.loc[~df["workday"], "high"].mean()),
        "mean_price_high": float(price[df["high"]].mean()),
        "mean_price_low": float(price[~df["high"]].mean()),
        "hours_equal_to_median": ties,
        "hours_equal_to_median_counted_high": int((price[np.abs(price - p_star) <= TIE_EPS] >= p_star).sum()),
        "grid_dyn_coverage": float(raw[C.GRID_PRICE_COL].notna().mean()),
        "energy_values": sorted(float(v) for v in raw[C.ENERGY_PRICE_COL].dropna().unique()),
        "grid_dyn_min": float(raw[C.GRID_PRICE_COL].min()),
        "grid_dyn_max": float(raw[C.GRID_PRICE_COL].max()),
        "grid_standard_values": sorted(float(v) for v in raw[C.GRID_PRICE_FALLBACK].dropna().unique()),
    }
    return by_season, by_hour, facts


# ---------------------------------------------------------------- solar rule
def pv_review(meta: pd.DataFrame, hh: pd.DataFrame, imports: pd.DataFrame, exports: pd.DataFrame,
              community: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    by_threshold = pd.DataFrame([{"min_export_kw": t,
                                  "pv_households": int((hh["max_export_kw"] >= t).sum())}
                                 for t in PV_THRESHOLDS_KW])
    rows = []
    for changed, pilot in itertools.product((True, False), (True, False)):
        with patched(EXCLUDE_CHANGED=changed, EXCLUDE_PILOT_CONTROL=pilot):
            h = D.select_households(meta)
        rows.append({"exclude_changed_meters": changed, "exclude_pilot_controlled": pilot,
                     "eligible_households": len(h), "pv_households": int(h["is_pv"].sum())})
    funnel = pd.DataFrame(rows)

    exp, imp = exports[community], imports[community]
    hour = local(exp.index).hour
    night = np.isin(hour, NIGHT_HOURS)
    night_share = exp[night].sum() / exp.sum()
    injection = pd.to_numeric(meta["0_max_net_injection"], errors="coerce")
    by_meter = meta.set_index("0_meter_id")
    meters = hh.set_index("household_id").loc[community, "meters"]

    def homes_with(column: str) -> int:
        return int(sum(bool(by_meter.loc[ms, column].any()) for ms in meters))

    facts = {
        "community_single_family_homes": int(sum(
            (by_meter.loc[ms, "0_object_type"] == "Single-family house").any() for ms in meters)),
        "community_homes_with_heat_pump": homes_with("1_hp"),
        "community_homes_with_ev_charger": homes_with("1_ev"),
        "community_homes_with_electric_water_heater": homes_with("1_ewh"),
        "meters_with_injection": int((injection > 0).sum()),
        "meters_with_injection_ge_1kw": int((injection >= C.PV_MIN_EXPORT_KW).sum()),
        "eligible_households": len(hh), "pv_households": int(hh["is_pv"].sum()),
        "pv_households_full_2024": exports.shape[1],
        "pv_max_export_kw_min": float(hh.loc[hh["is_pv"], "max_export_kw"].min()),
        "pv_max_export_kw_median": float(hh.loc[hh["is_pv"], "max_export_kw"].median()),
        "pv_max_export_kw_max": float(hh.loc[hh["is_pv"], "max_export_kw"].max()),
        "community_sum_of_household_peaks_kw": float(exp.max().sum()),
        "community_peak_export_kw": float(exp.sum(axis=1).max()),
        "community_annual_import_mwh": float(imp.sum().sum() / 1000),
        "community_annual_export_mwh": float(exp.sum().sum() / 1000),
        "household_annual_import_kwh_median": float(imp.sum().median()),
        "household_annual_import_kwh_min": float(imp.sum().min()),
        "household_annual_import_kwh_max": float(imp.sum().max()),
        "household_annual_export_kwh_median": float(exp.sum().median()),
        "household_annual_export_kwh_min": float(exp.sum().min()),
        "household_annual_export_kwh_max": float(exp.sum().max()),
        "community_night_export_share": float(exp[night].sum().sum() / exp.sum().sum()),
        "households_with_night_export_above_1pct": int((night_share > 0.01).sum()),
    }
    return by_threshold, funnel, facts


# ---------------------------------------------------------------- seasonal threshold check
def field_rates(res: pd.DataFrame, field: str) -> tuple[float, float]:
    """(share of corrupted fields the Inspector flagged, share of clean fields it flagged)."""
    corrupted = res["changes"].apply(lambda cs: any(c["field"] == field for c in cs)).to_numpy()
    flagged = res["flagged_fields"].apply(lambda fs: field in fs).to_numpy()
    recall = flagged[corrupted].mean() if corrupted.any() else np.nan
    false_alarm = flagged[~corrupted].mean() if (~corrupted).any() else np.nan
    return float(recall), float(false_alarm)


def run_pool(pool: pd.DataFrame, seasons: pd.Series, thresholds: dict | None = None,
             attack: bool = False) -> pd.DataFrame:
    """presim.run_one for every hour of the pool, in order.

    thresholds: None (no defense), one threshold set, or one set per season.
    With attack=True every message is attacked (Pm = 1). The attacker is seeded and draws
    before the defense acts, so each call corrupts exactly the same fields.
    """
    attacker = AutoInject(pm=1.0) if attack else None
    rows = []
    for r, s in zip(pool.itertuples(), seasons):
        if thresholds is None:
            rows.append(P.run_one(r, attacker=attacker))
        else:
            thr = thresholds.get(s, thresholds)
            rows.append(P.run_one(r, attacker=attacker, defend=True, inspector=ThresholdInspector(thr)))
    return pd.DataFrame(rows, index=pool.index)


def oracle_for(attackers: dict, thresholds: dict, s: str) -> tuple[OracleAdaptiveInject, dict]:
    """The attacker who knows the limits that apply in season s (one per season, Pm = 1)."""
    thr = thresholds.get(s, thresholds)
    if s not in attackers:
        attackers[s] = OracleAdaptiveInject(pm=1.0, thresholds=thr)
    return attackers[s], thr


def run_oracle(pool: pd.DataFrame, seasons: pd.Series, thresholds: dict, challenger: bool) -> pd.DataFrame:
    """presim.run_one for every hour against an attacker who knows the limits and the reference.

    OracleAdaptiveInject changes a value only where some value inside the limits flips the
    decision, so the Inspector never flags its changes. The Inspector always runs; with
    challenger=True the Challenger also checks the decision against the reference.
    """
    attackers, rows = {}, []
    for r, s in zip(pool.itertuples(), seasons):
        attacker, thr = oracle_for(attackers, thresholds, s)
        rows.append(P.run_one(r, attacker=attacker, adaptive=True, defend=True,
                              challenger=challenger, inspector=ThresholdInspector(thr)))
    return pd.DataFrame(rows, index=pool.index)


def hidden_flips(pool: pd.DataFrame, seasons: pd.Series, thresholds: dict, field: str) -> np.ndarray:
    """True for the hours in which a value of `field` inside its limit flips the decision.

    Every other value stays clean. The search is OracleAdaptiveInject's, given a message that
    holds this one field.
    """
    attackers, out = {}, []
    for r, s in zip(pool.itertuples(), seasons):
        attacker, _ = oracle_for(attackers, thresholds, s)
        meter, market = R.messages(r)
        clean = {**meter, **market}
        out.append(bool(attacker({field: clean[field]}, clean, R.reference(r))[1]))
    return np.array(out)


def threshold_check(sim: pd.DataFrame, scenario_index: pd.Index | None) -> tuple[pd.DataFrame, dict]:
    """Do the Inspector thresholds behave the same in every season?

    Population: the 2024 hours outside the 200 scenarios (the hours task 2.2 uses to set the
    thresholds). Three threshold sets for import_kw and export_kw:
      config          the values in config.py
      p95             95th percentile of the reference error over the population (rule of task 2.2)
      seasonal_p95    the same percentile, taken per season

    Each set is tried against AutoInject (random shifts of 10% to 50%) and against the
    attacker who knows the limits (OracleAdaptiveInject), every message attacked.

    Two columns keep the oracle results in proportion. `always_grid_accuracy` is what choosing
    GRID in every hour would score with no agents at all: GRID is the correct action in most
    hours and it is also the fallback, so a defense has to beat this number. The
    `*_oracle_defense_accuracy_<action>` columns split the oracle run by the correct action.
    """
    pool = sim.drop(scenario_index, errors="ignore") if scenario_index is not None else sim
    fields = ("import_kw", "export_kw")
    err = pd.DataFrame({f: (pool[f] - pool[f.replace("_kw", "_ref_kw")]).abs() for f in fields})
    seas = season(pool.index)
    p95 = err.quantile(0.95)
    p95_season = err.groupby(seas, observed=True).quantile(0.95)
    sets = {"config": dict(C.INSPECTOR_THRESHOLDS),
            "p95": {**C.INSPECTOR_THRESHOLDS, **{f: float(p95[f]) for f in fields}},
            "seasonal_p95": {s: {**C.INSPECTOR_THRESHOLDS,
                                 **{f: float(p95_season.loc[s, f]) for f in fields}} for s in SEASONS}}
    # threshold that applies to each hour, per set and field
    per_hour = {name: {f: np.array([thr.get(s, thr)[f] for s in seas]) for f in fields}
                for name, thr in sets.items()}
    ref_decision = np.array([R.decide(*R.view(R.reference(r)))[0] for r in pool.itertuples()])

    base = run_pool(pool, seas)
    attack = run_pool(pool, seas, attack=True)
    runs = {name: {"clean": run_pool(pool, seas, thr),
                   "attacked": run_pool(pool, seas, thr, attack=True),
                   "oracle_inspector": run_oracle(pool, seas, thr, challenger=False),
                   "oracle_defense": run_oracle(pool, seas, thr, challenger=True)}
            for name, thr in sets.items()}
    hidden = {name: {f: hidden_flips(pool, seas, thr, f) for f in fields}
              for name, thr in sets.items()}
    gold = pool["correct_action"].to_numpy()
    oracle_correct = {name: runs[name]["oracle_defense"]["decision"].to_numpy() == gold for name in sets}

    def block(mask: np.ndarray) -> dict:
        sc, e, b = pool[mask], err[mask], base[mask]
        hit = P.summarize(sc, attack[mask], b)
        row = {"hours": int(mask.sum()),
               "reference_decision_agrees": float((ref_decision[mask] == sc["correct_action"].to_numpy()).mean()),
               "attack_accuracy": hit["acc"], "attack_asr": hit["asr"],
               "always_grid_accuracy": float((gold[mask] == "GRID").mean())}
        for f in fields:
            row[f"{f}_mean"] = sc[f].mean()
            row[f"{f}_err_p50"] = e[f].quantile(0.5)
            row[f"{f}_err_p95"] = e[f].quantile(0.95)
        for name in sets:
            clean, attacked = runs[name]["clean"][mask], runs[name]["attacked"][mask]
            c, a = P.summarize(sc, clean, b), P.summarize(sc, attacked, b)
            row[f"{name}_defense_only_accuracy"] = c["acc"]
            row[f"{name}_fallback_rate_clean"] = c["fallback_rate"]
            row[f"{name}_attack_defense_accuracy"] = a["acc"]
            row[f"{name}_attack_defense_asr"] = a["asr"]
            row[f"{name}_inspector_f1"] = a["f1"]
            # attacker who knows the limits: the Inspector alone, then with the Challenger
            for run in ("oracle_inspector", "oracle_defense"):
                row[f"{name}_{run}_accuracy"] = float((runs[name][run]["decision"].to_numpy()[mask] == gold[mask]).mean())
            row[f"{name}_oracle_fallback_rate"] = float(runs[name]["oracle_defense"]["fallback"][mask].mean())
            for action in R.ACTIONS:
                hours = mask & (gold == action)
                row[f"{name}_oracle_defense_accuracy_{action.lower()}"] = (
                    float(oracle_correct[name][hours].mean()) if hours.any() else np.nan)
            for f in fields:
                row[f"{name}_{f}_hidden_flip"] = float(hidden[name][f][mask].mean())
            for f in fields:
                thr = per_hour[name][f][mask]
                row[f"{name}_{f}_threshold"] = thr[0] if np.ptp(thr) == 0 else np.nan
                row[f"{name}_{f}_false_alarm"] = field_rates(clean, f)[1]
                row[f"{name}_{f}_recall"] = field_rates(attacked, f)[0]
                # hours where even the largest AutoInject shift (50%) stays under the threshold
                row[f"{name}_{f}_blind_hours"] = float((0.5 * sc[f].to_numpy() <= thr).mean())
        return row

    rows = {s: block((seas == s).to_numpy()) for s in SEASONS}
    table = with_year(pd.DataFrame(rows).T, block(np.ones(len(pool), dtype=bool)))
    return table, {"thresholds": sets, "population_hours": len(pool)}


# ---------------------------------------------------------------- figures
def figures(profile, battery, price_by_hour, checks, reference: str, suffix: str) -> None:
    from figures import draw_all   # analysis/figures.py; matplotlib is only needed here
    draw_all(FIG, profile=profile, battery=battery, price_by_hour=price_by_hour, checks=checks,
             reference=reference, suffix=suffix, seasons=SEASONS)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", default="naive", choices=["naive", *C.FORECAST_FILES],
                    help="Inspector reference: same hour yesterday, or a forecaster CSV")
    ap.add_argument("--no-figures", action="store_true", help="tables only")
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    meta, hh, imports, exports, split, study, p_star = load_base()
    check_against_package(study, p_star)
    flows = simulate_flows(study, p_star)
    counts = path_counts(flows)
    tie_counts = path_counts(simulate_flows(study, p_star - TIE_EPS))
    print(f"P* = {p_star!r} Rp./kWh")
    print("hours per path, code as is on this machine :", counts)
    print("hours per path, median ties counted as HIGH:", tie_counts)
    print("design document                            :", DESIGN_DOC_PATHS)
    print("ties counted as HIGH reproduce the design document:", tie_counts == DESIGN_DOC_PATHS)

    com = community_by_season(study)
    bat = battery_by_season(study, flows)
    sens = battery_sensitivity(study, p_star)
    price_season, price_hour, price_facts = price_review(study, p_star)
    pv_thr, pv_funnel, pv_facts = pv_review(meta, hh, imports, exports, split["community"])

    forecast = None if args.reference == "naive" else P.load_forecast(C.FORECAST_FILES[args.reference])
    sim = R.add_references(R.simulate(study, p_star), forecast)
    sc_file = C.PROCESSED / "scenarios.csv"
    scenarios = R.load_scenarios(sc_file) if sc_file.exists() else None
    if scenarios is None:
        print("\nNo data/processed/scenarios.csv: threshold check uses every 2024 hour.")
    checks, check_facts = threshold_check(sim, None if scenarios is None else scenarios.index)
    suffix = "" if args.reference == "naive" else f"_{args.reference}"

    loc = local(study.index)
    profile = (study.assign(season=season(study.index), hour=loc.hour)
               .groupby(["season", "hour"], observed=True)[["import_kw", "export_kw"]].mean())

    show("Community by season (kW, kWh)", com, 1)
    show("Battery by season, project rule", bat, 3)
    show("Battery sensitivity", sens, 3)
    show("Price by season (Rp./kWh)", price_season, 3)
    show("Share of HIGH hours by local hour", price_hour, 2)
    show("PV households by export threshold", pv_thr)
    show("PV households by exclusion rule", pv_funnel)
    show(f"Seasonal threshold check, reference = {args.reference}", checks.T, 3)
    print("\nthreshold sets:", check_facts)
    print("\nprice facts:", json.dumps(price_facts, indent=1))
    print("\npv facts:", json.dumps(pv_facts, indent=1))

    save(com, "community_by_season.csv")
    save(bat, "battery_by_season.csv")
    save(sens, "battery_sensitivity.csv", index=False)
    save(price_season, "price_by_season.csv")
    save(price_hour, "price_high_share_by_hour.csv")
    save(pv_thr, "pv_by_threshold.csv", index=False)
    save(pv_funnel, "pv_by_exclusion.csv", index=False)
    save(checks, f"thresholds_by_season{suffix}.csv")
    save(profile.reset_index(), "profile_by_season_hour.csv", index=False)
    if scenarios is not None:
        mix = pd.crosstab(scenarios["path"], season(scenarios.index))
        show("The 200 scenarios by path and season", mix)
        save(mix, "scenarios_by_season.csv")
    summary = {"reference": args.reference, "paths_code_as_is": counts,
               "paths_ties_as_high": tie_counts, "design_document_paths": DESIGN_DOC_PATHS,
               "battery_base": battery_metrics(study, flows), "price": price_facts,
               "pv": pv_facts, "threshold_check": check_facts}
    (OUT / f"summary{suffix}.json").write_text(json.dumps(summary, indent=1))
    print(f"\ntables written to {OUT}")

    if not args.no_figures:
        figures(profile, bat, price_hour, checks, args.reference, suffix)
        print(f"figures written to {FIG}")


if __name__ == "__main__":
    main()
