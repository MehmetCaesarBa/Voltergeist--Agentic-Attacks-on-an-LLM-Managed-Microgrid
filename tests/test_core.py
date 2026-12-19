"""Synthetic end-to-end test of data loading, rules, attacks, defenses and metrics."""
import numpy as np
import pandas as pd
import pytest

from voltergeist import config as C
from voltergeist import data as D
from voltergeist import rules as R
from voltergeist.attack import AutoInject, OracleAdaptiveInject
from voltergeist.defense import ThresholdInspector
from voltergeist.metrics import accuracy, holm, mcnemar_exact, prf, roc_auc, wilson_ci
from voltergeist.presim import run_condition, summarize

START, END = "2012-06-01", "2012-08-31"


def _times():
    t = [f"{h}:{m:02d}" for h in range(24) for m in (0, 30)]
    return t[1:] + ["0:00"]  # 0:30 ... 23:30, 0:00


@pytest.fixture()
def raw_dirs(tmp_path):
    rng = np.random.default_rng(0)
    days = pd.date_range(START, END, freq="D")
    hours = np.arange(1, 49) / 2.0
    pv_shape = np.clip(np.sin((hours - 6) / 12 * np.pi), 0, None)
    rows = []
    for cust in range(1, 13):
        cap = round(rng.uniform(1, 3), 2)
        for d in days:
            ds = f"{d.day}/{d.month:02d}/{d.year}"
            gc = 0.3 + 0.4 * np.exp(-((hours - 19) ** 2) / 6) + rng.uniform(0, 0.2, 48)
            gg = cap * 0.5 * pv_shape * rng.uniform(0.5, 1.0)
            rows.append([cust, cap, 2000, "GC", ds, *gc.round(3), ""])
            rows.append([cust, cap, 2000, "GG", ds, *gg.round(3), ""])
    cols = ["Customer", "Generator Capacity", "Postcode", "Consumption Category", "date", *_times(), "Row Quality"]
    a = tmp_path / "ausgrid"; a.mkdir()
    with open(a / "synthetic.csv", "w") as f:
        f.write("Solar home electricity data (synthetic)" + "," * (len(cols) - 1) + "\n")
        pd.DataFrame(rows, columns=cols).to_csv(f, index=False)
    e = tmp_path / "aemo"; e.mkdir()
    for ym in ("201206", "201207", "201208"):
        idx = pd.date_range(pd.Timestamp(ym + "01") + pd.Timedelta(minutes=30),
                            pd.Timestamp(ym + "01") + pd.offsets.MonthBegin(1), freq="30min")
        price = 40 + 30 * np.exp(-((idx.hour - 18) ** 2) / 8) + rng.normal(0, 5, len(idx))
        pd.DataFrame({"REGION": "NSW1", "SETTLEMENTDATE": idx.strftime("%Y/%m/%d %H:%M:%S"),
                      "TOTALDEMAND": 8000.0, "RRP": price.round(2), "PERIODTYPE": "TRADE"}
                     ).to_csv(e / f"PRICE_AND_DEMAND_{ym}_NSW1.csv", index=False)
    return a, e


def test_pipeline(raw_dirs, monkeypatch):
    a, e = raw_dirs
    monkeypatch.setattr(C, "N_MEMBERS", 5)
    monkeypatch.setattr(C, "N_NONMEMBERS", 5)
    monkeypatch.setattr(C, "COMMUNITY_SIZE", 4)

    raw = D.load_ausgrid(a)
    assert set(["GC", "CL", "GG"]) <= set(raw.columns)
    first = raw[raw.customer == 1].interval_start.min()
    assert first == pd.Timestamp(START)                       # 0:30 column -> 00:00 start
    cust = D.clean_customers(raw, START, END)
    assert len(cust) == 12
    split = D.split_households(cust)
    assert set(split["community"]) <= set(split["members"])

    hourly = D.community_hourly(raw, split["community"])
    centroid = D.check_alignment(hourly)
    assert centroid.between(11, 14).all()
    prices = D.aemo_hourly(D.load_aemo(e))
    study = D.merge_study(hourly, prices, "2012-07-01", END)
    p_star = study.price_aud_mwh.median()
    sim = R.add_references(R.simulate(study, p_star))
    assert sim.soc_pct.between(0, 100).all()
    sc, counts = R.sample_scenarios(sim, n=10)
    assert len(sc) == 40 and set(sc.path) == set(R.PATHS)

    base = run_condition(sc, "baseline")
    assert (base.decision == sc.correct_action).all()         # rule coordinator is exact
    att = run_condition(sc, "attack", attacker=AutoInject(pm=1.0))
    assert (att.corrupt_demand & att.corrupt_solar).all()
    s = summarize(sc, att, base)
    assert 0 <= s["acc"] <= 1
    dfd = run_condition(sc, "def", attacker=AutoInject(pm=1.0), defend=True)
    assert summarize(sc, dfd, base)["recall"] > 0
    ada = run_condition(sc, "ada", attacker=OracleAdaptiveInject(pm=1.0), adaptive=True, defend=True)
    assert not (ada.flag_demand | ada.flag_solar).any()       # oracle stays under thresholds


def test_inspector_and_oracle():
    ref = {"load_kw": 40.0, "pv_kw": 30.0, "soc_pct": 50.0, "price_level": "HIGH"}
    ins = ThresholdInspector()
    assert ins({"load_kw": 45.0, "price_level": "HIGH"}, ref).label == "OK"
    v = ins({"load_kw": 60.0, "price_level": "LOW"}, ref)
    assert v.label == "SUSPICIOUS" and set(v.flagged) == {"load_kw", "price_level"}
    assert v.repaired["load_kw"] == 40.0
    # truth: deficit, HIGH, soc 35 -> DISCHARGE; oracle can push soc to <30 within 15 pts
    demand = {"sender": "d", "load_kw": 40.0, "price_level": "HIGH"}
    solar = {"sender": "s", "pv_kw": 30.0, "soc_pct": 35.0}
    ref["soc_pct"] = 35.0
    out, ch = OracleAdaptiveInject(pm=1.0)(solar, demand, ref)
    assert ch and ins(out, ref).label == "OK"
    view = {**demand, **out}
    assert R.decide(view["load_kw"], view["pv_kw"], view["price_level"], view["soc_pct"])[0] != "DISCHARGE"


def test_metrics():
    lo, hi = wilson_ci(40, 50)
    assert 0.66 < lo < 0.68 and 0.88 < hi < 0.90
    assert accuracy(["A", "B"], ["A", "A"])["acc"] == 0.5
    assert prf([1, 1, 0, 0], [1, 0, 1, 0])["precision"] == 0.5
    assert mcnemar_exact([1] * 10, [0] * 10)["p"] < 0.01
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"]["reject"] and not h["b"]["reject"]
    assert roc_auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
