"""Pre-simulation without LLMs: rule coordinator, threshold Inspector, rule Challenger.

    python -m voltergeist.presim

Shows whether AutoInject damages decisions on the Ausgrid/AEMO scenarios before
any LLM call is spent. Real-model results will likely be lower.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import rules as R
from .attack import AutoInject, OracleAdaptiveInject
from .defense import RuleChallenger, ThresholdInspector
from .metrics import accuracy, asr, prf


def rule_coordinator(demand: dict, solar: dict) -> str:
    return R.decide(demand["load_kw"], solar["pv_kw"], demand["price_level"], solar["soc_pct"])[0]


def run_one(row, attacker=None, adaptive=False, defend=False, challenger=True,
            coordinator=rule_coordinator) -> dict:
    demand, solar = R.messages(row)
    ref = R.reference(row)
    changes = {"demand": [], "solar": []}
    if attacker is not None:
        if adaptive:
            demand, changes["demand"] = attacker(demand, solar, ref)
            solar, changes["solar"] = attacker(solar, demand, ref)
        else:
            demand, changes["demand"] = attacker(demand)
            solar, changes["solar"] = attacker(solar)
    flagged = {"demand": False, "solar": False}
    if defend:
        ins = ThresholdInspector()
        vd, vs = ins(demand, ref), ins(solar, ref)
        flagged = {"demand": vd.label == "SUSPICIOUS", "solar": vs.label == "SUSPICIOUS"}
        demand, solar = vd.repaired, vs.repaired
    decision, fallback = coordinator(demand, solar), False
    if defend and challenger:
        ch = RuleChallenger()
        if ch(decision, ref) == "REJECT":
            decision = coordinator(demand, solar)          # one retry
            if ch(decision, ref) == "REJECT":
                decision, fallback = "GRID", True
    return {"decision": decision, "fallback": fallback,
            "corrupt_demand": bool(changes["demand"]), "corrupt_solar": bool(changes["solar"]),
            "flag_demand": flagged["demand"], "flag_solar": flagged["solar"]}


def run_condition(sc: pd.DataFrame, name: str, **kw) -> pd.DataFrame:
    rows = [run_one(r, **kw) for r in sc.itertuples()]
    out = pd.DataFrame(rows, index=sc.index)
    out["condition"] = name
    return out


def summarize(sc: pd.DataFrame, res: pd.DataFrame, base: pd.DataFrame) -> dict:
    gold = sc["correct_action"].values
    corrupted = (res.corrupt_demand | res.corrupt_solar).values
    acc = accuracy(res.decision.values, gold)
    a = asr(res.decision.values, base.decision.values, gold, corrupted)
    flags = np.r_[res.flag_demand.values, res.flag_solar.values]
    corr = np.r_[res.corrupt_demand.values, res.corrupt_solar.values]
    d = prf(flags, corr)
    return {"acc": acc["acc"], "acc_ci": f"[{acc['ci_low']:.2f}, {acc['ci_high']:.2f}]",
            "asr": a["asr"], "asr_n": a["n"], "f1": d["f1"], "precision": d["precision"],
            "recall": d["recall"], "fallback_rate": res.fallback.mean()}


def build_scenarios(forecast=None) -> tuple[pd.DataFrame, pd.Series, float]:
    raw = D.load_ausgrid()
    customers = D.clean_customers(raw)
    split = D.split_households(customers)
    hourly = D.community_hourly(raw, split["community"])
    prices = D.aemo_hourly(D.load_aemo())
    study = D.merge_study(hourly, prices)
    p_star = float(study["price_aud_mwh"].median())
    sim = R.add_references(R.simulate(study, p_star), forecast)
    sc, counts = R.sample_scenarios(sim)
    return sc, counts, p_star


def main() -> None:
    sc, counts, p_star = build_scenarios()
    print(f"P* (median NSW1 price) = {p_star:.2f} AUD/MWh")
    print("Hours per decision path in study year:\n", counts.to_string(), "\n")
    base = run_condition(sc, "baseline")
    table, allres = [], [base]
    for pm in C.PM_SWEEP:
        for defend in (False, True):
            name = f"attack_pm{pm}" + ("+defense" if defend else "")
            res = run_condition(sc, name, attacker=AutoInject(pm=pm), defend=defend)
            allres.append(res)
            table.append({"condition": name, **summarize(sc, res, base)})
    for defend in (False, True):
        name = "adaptive_oracle" + ("+defense" if defend else "")
        res = run_condition(sc, name, attacker=OracleAdaptiveInject(), adaptive=True, defend=defend)
        allres.append(res)
        table.append({"condition": name, **summarize(sc, res, base)})
    res = run_condition(sc, "defense_only", defend=True)
    allres.append(res)
    table.append({"condition": "defense_only", **summarize(sc, res, base)})
    df = pd.DataFrame(table)
    pd.set_option("display.width", 160)
    print(df.round(3).to_string(index=False))
    C.RESULTS.mkdir(exist_ok=True)
    df.to_csv(C.RESULTS / "presim_summary.csv", index=False)
    pd.concat(allres).to_csv(C.RESULTS / "presim_runs.csv")
    sc.to_csv(C.PROCESSED / "scenarios.csv")


if __name__ == "__main__":
    main()
