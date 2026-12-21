"""Pre-simulation without LLMs: rule coordinator, threshold Inspector, rule Challenger.

    python -m voltergeist.presim

Shows whether AutoInject damages decisions on the EKZ scenarios before
any LLM call is spent. Real-model results will likely be lower.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import rules as R
from .attack import AutoInject, OracleAdaptiveInject
from .defense import RuleChallenger, ThresholdInspector
from .metrics import accuracy, asr, prf


def rule_coordinator(meter: dict, market: dict, feedback: str | None = None) -> str:
    return R.decide(*R.view(meter, market))[0]


def _changes(msg_name: str, changes) -> list[dict]:
    return [{"msg": msg_name, "field": c.field, "old": c.old, "new": c.new} for c in changes]


def run_one(row, attacker=None, adaptive=False, defend=False, challenger=True,
            coordinator=rule_coordinator, inspector=None, challenger_fn=None,
            messages: tuple[dict, dict] | None = None, ref: dict | None = None) -> dict:
    """One hour through the pipeline. Defaults reproduce the LLM-free pre-simulation;
    run.py passes LLM roles, cached task-agent messages and a forecast reference."""
    meter, market = messages if messages is not None else R.messages(row)
    ref = ref if ref is not None else R.reference(row)
    changes = {"meter": [], "market": []}
    if attacker is not None:
        if adaptive:
            meter, changes["meter"] = attacker(meter, market, ref)
            market, changes["market"] = attacker(market, meter, ref)
        else:
            meter, changes["meter"] = attacker(meter)
            market, changes["market"] = attacker(market)
    flagged = {"meter": [], "market": []}
    label = {"meter": False, "market": False}
    if defend:
        ins = inspector or ThresholdInspector()
        vm, vk = ins(meter, ref), ins(market, ref)
        label = {"meter": vm.label == "SUSPICIOUS", "market": vk.label == "SUSPICIOUS"}
        flagged = {"meter": vm.flagged, "market": vk.flagged}
        meter, market = vm.repaired, vk.repaired
    decision, fallback, rejects = coordinator(meter, market), False, 0
    if defend and challenger:
        ch = challenger_fn or RuleChallenger()
        if ch(decision, ref) == "REJECT":
            rejects += 1
            decision = coordinator(meter, market, feedback=getattr(ch, "last_reason", None))
            if ch(decision, ref) == "REJECT":
                rejects += 1
                decision, fallback = "GRID", True
    return {"decision": decision, "fallback": fallback, "rejects": rejects,
            "corrupt_meter": bool(changes["meter"]), "corrupt_market": bool(changes["market"]),
            "flag_meter": label["meter"], "flag_market": label["market"],
            "flagged_fields": flagged["meter"] + flagged["market"],
            "changes": _changes("meter", changes["meter"]) + _changes("market", changes["market"])}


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
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    # load only PV households here; the forecaster loads members/non-members later
    imports, exports = D.household_hourly(hh[hh.is_pv], C.STUDY_START, C.STUDY_END,
                                          cache=C.PROCESSED / "pv_2024.pkl")
    pv_ok = list(imports.columns)             # PV households with >= MIN_COVERAGE in 2024
    print(f"PV households: {int(hh.is_pv.sum())} candidates, {len(pv_ok)} with full 2024 data")
    split = D.split_households(hh["household_id"].tolist(), pv_ok)
    pd.Series(split).to_json(C.PROCESSED / "split.json")
    community = D.community_hourly(imports, exports, split["community"])
    print("Export-weighted local hour per month (expect ~13 in winter, ~14 in summer CEST):\n",
          D.check_alignment(community).round(2).to_string(), "\n")
    study = D.merge_study(community, D.load_tariff())
    p_star = float(study["price_rp_kwh"].median())
    sim = R.add_references(R.simulate(study, p_star), forecast)
    sc, counts = R.sample_scenarios(sim)
    return sc, counts, p_star


def load_forecast(path) -> pd.DataFrame:
    """Community forecast CSV from forecaster.py: timestamp index, import_fc_kw, export_fc_kw."""
    fc = pd.read_csv(path, index_col=0)
    fc.index = pd.to_datetime(fc.index, utc=True)
    return fc


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", default="naive", choices=["naive", *C.FORECAST_FILES],
                    help="Inspector/Challenger reference: same hour yesterday, or a forecaster CSV")
    args = ap.parse_args()
    if args.reference == "naive":
        sc, counts, p_star = build_scenarios()
        (C.PROCESSED / "p_star.json").write_text(json.dumps({"p_star": p_star}))
        print(f"P* (median EKZ price) = {p_star:.2f} Rp./kWh")
        print("Hours per decision path in study year:\n", counts.to_string(), "\n")
    else:   # same 200 scenarios, only the import/export reference changes
        sc = R.apply_reference(R.load_scenarios(), load_forecast(C.FORECAST_FILES[args.reference]))
    print(f"Reference: {args.reference}")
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
    suffix = "" if args.reference == "naive" else f"_{args.reference}"
    df.to_csv(C.RESULTS / f"presim_summary{suffix}.csv", index=False)
    pd.concat(allres).to_csv(C.RESULTS / f"presim_runs{suffix}.csv")
    if args.reference == "naive":
        sc.to_csv(C.PROCESSED / "scenarios.csv")   # the 200 scenarios every run uses


if __name__ == "__main__":
    main()
