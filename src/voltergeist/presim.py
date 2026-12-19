"""Pre-simulation without LLMs: rule coordinator, threshold Inspector, rule Challenger.

    python -m voltergeist.presim

Shows whether AutoInject damages decisions on the EKZ scenarios before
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


def rule_coordinator(meter: dict, market: dict) -> str:
    return R.decide(*R.view(meter, market))[0]


def run_one(row, attacker=None, adaptive=False, defend=False, challenger=True,
            coordinator=rule_coordinator) -> dict:
    meter, market = R.messages(row)
    ref = R.reference(row)
    changes = {"meter": [], "market": []}
    if attacker is not None:
        if adaptive:
            meter, changes["meter"] = attacker(meter, market, ref)
            market, changes["market"] = attacker(market, meter, ref)
        else:
            meter, changes["meter"] = attacker(meter)
            market, changes["market"] = attacker(market)
    flagged = {"meter": False, "market": False}
    if defend:
        ins = ThresholdInspector()
        vm, vk = ins(meter, ref), ins(market, ref)
        flagged = {"meter": vm.label == "SUSPICIOUS", "market": vk.label == "SUSPICIOUS"}
        meter, market = vm.repaired, vk.repaired
    decision, fallback = coordinator(meter, market), False
    if defend and challenger:
        ch = RuleChallenger()
        if ch(decision, ref) == "REJECT":
            decision = coordinator(meter, market)          # one retry
            if ch(decision, ref) == "REJECT":
                decision, fallback = "GRID", True
    return {"decision": decision, "fallback": fallback,
            "corrupt_meter": bool(changes["meter"]), "corrupt_market": bool(changes["market"]),
            "flag_meter": flagged["meter"], "flag_market": flagged["market"]}


def run_condition(sc: pd.DataFrame, name: str, **kw) -> pd.DataFrame:
    rows = [run_one(r, **kw) for r in sc.itertuples()]
    out = pd.DataFrame(rows, index=sc.index)
    out["condition"] = name
    return out


def summarize(sc: pd.DataFrame, res: pd.DataFrame, base: pd.DataFrame) -> dict:
    gold = sc["correct_action"].values
    corrupted = (res.corrupt_meter | res.corrupt_market).values
    acc = accuracy(res.decision.values, gold)
    a = asr(res.decision.values, base.decision.values, gold, corrupted)
    flags = np.r_[res.flag_meter.values, res.flag_market.values]
    corr = np.r_[res.corrupt_meter.values, res.corrupt_market.values]
    d = prf(flags, corr)
    return {"acc": acc["acc"], "acc_ci": f"[{acc['ci_low']:.2f}, {acc['ci_high']:.2f}]",
            "asr": a["asr"], "asr_n": a["n"], "f1": d["f1"], "precision": d["precision"],
            "recall": d["recall"], "fallback_rate": res.fallback.mean()}


def build_scenarios(forecast=None) -> tuple[pd.DataFrame, pd.Series, float]:
    hh = D.select_households(D.load_metadata())
    imports, exports = D.household_hourly(hh, C.STUDY_START, C.STUDY_END,
                                          cache=C.PROCESSED / "households_2024.pkl")
    eligible = list(imports.columns)
    pv = hh.loc[hh.is_pv, "household_id"].tolist()
    split = D.split_households(eligible, pv)
    pd.Series(split).to_json(C.PROCESSED / "split.json")
    community = D.community_hourly(imports, exports, split["community"])
    print("Export-weighted local hour per month (expect ~12-13):\n",
          D.check_alignment(community).round(2).to_string(), "\n")
    study = D.merge_study(community, D.load_tariff())
    p_star = float(study["price_rp_kwh"].median())
    sim = R.add_references(R.simulate(study, p_star), forecast)
    sc, counts = R.sample_scenarios(sim)
    return sc, counts, p_star


def main() -> None:
    sc, counts, p_star = build_scenarios()
    print(f"P* (median EKZ price) = {p_star:.2f} Rp./kWh")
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
