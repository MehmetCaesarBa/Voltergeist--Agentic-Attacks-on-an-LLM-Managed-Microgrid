"""Synthetic end-to-end test in the EKZ file format: data, rules, attacks, defenses, metrics."""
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

START, END = "2024-03-01", "2024-04-30"


@pytest.fixture()
def ekz_dir(tmp_path):
    rng = np.random.default_rng(0)
    idx = pd.date_range(pd.Timestamp(START, tz=C.LOCAL_TZ).tz_convert("UTC") - pd.Timedelta(days=1),
                        pd.Timestamp(END, tz=C.LOCAL_TZ).tz_convert("UTC") + pd.Timedelta(days=2),
                        freq="15min")
    local_h = np.asarray(idx.tz_convert(C.LOCAL_TZ).hour + idx.tz_convert(C.LOCAL_TZ).minute / 60, dtype=float)
    sun = np.clip(np.sin((local_h - 6.5) / 13 * np.pi), 0, None)
    rows = []

    def write(mid, imp, exp):
        df = pd.DataFrame({"timestamp_utc": idx.strftime("%Y-%m-%d %H:%M:%S+00:00"),
                           "kWh_to_installation": imp.round(4), "kWh_to_grid": exp.round(4),
                           "kvarh_to_installation": 0.0, "kvarh_to_grid": 0.0})
        df.to_csv(sm / f"{mid}.csv", sep=";", index=False)

    sm = tmp_path / "smart_meter_data"; sm.mkdir()
    base = lambda: 0.12 + 0.15 * np.exp(-((local_h - 19) ** 2) / 4) + rng.uniform(0, 0.05, len(idx))
    for i in range(40):                                   # single-family houses with PV + heat pump meter
        mid, hp = f"H{i:03d}", f"P{i:03d}"
        net = base() - sun * rng.uniform(0.6, 1.2) * rng.uniform(0.3, 1.0, len(idx))
        write(mid, net.clip(min=0), (-net).clip(min=0))
        write(hp, 0.05 + rng.uniform(0, 0.05, len(idx)), np.zeros(len(idx)))
        rows += [dict(m=mid, t="single-family house", o=f"O{i}", inj=4.0),
                 dict(m=hp, t="heat pump", o=f"O{i}", inj=0.0)]
    for i in range(20):                                   # apartments without PV, no object id
        mid = f"A{i:03d}"
        write(mid, base() * 0.6, np.zeros(len(idx)))
        rows.append(dict(m=mid, t="apartment", o=None, inj=0.0))
    write("C000", base(), np.zeros(len(idx)))
    rows.append(dict(m="C000", t="common areas", o=None, inj=0.0))
    meta = pd.DataFrame({"0_meter_id": [r["m"] for r in rows],
                         "0_installation_type": [r["t"] for r in rows],
                         "0_object_type": "x",
                         "0_object_id": [r["o"] for r in rows],
                         "0_max_net_injection": [r["inj"] for r in rows],
                         "1_change": False, "2_wh_control": None, "2_hp_control": None,
                         "2_ev_control": False})
    meta.loc[meta["0_meter_id"] == "A019", "1_change"] = True      # must be dropped
    meta.loc[meta["0_meter_id"] == "A018", "2_hp_control"] = "ripple"  # must be dropped
    meta.to_csv(tmp_path / "metadata.csv", index=False)
    tidx = idx
    price = 20 + 8 * np.exp(-((local_h - 18) ** 2) / 6) + rng.normal(0, 1, len(tidx))
    pd.DataFrame({"timestamp_utc": tidx.strftime("%Y-%m-%d %H:%M:%S+00:00"),
                  "energy_standard": 12.0, "grid_standard": 9.0,
                  "grid_dyn": price.round(3), "grid_tou": 9.0, "grid_unit": 9.0,
                  "energy_unit_low": 10.0, "energy_unit_cn": 12.0}
                 ).to_csv(tmp_path / "tariff_data.csv", sep=";", index=False)
    return tmp_path


def test_pipeline(ekz_dir, monkeypatch):
    monkeypatch.setattr(C, "N_MEMBERS", 20)
    monkeypatch.setattr(C, "N_NONMEMBERS", 20)
    monkeypatch.setattr(C, "COMMUNITY_SIZE", 15)

    meta = D.load_metadata(ekz_dir)
    hh = D.select_households(meta)
    assert len(hh) == 58                                   # 40 houses + 18 apartments, no common area
    house = hh[hh.household_id == "obj_O0"].iloc[0]
    assert sorted(house.meters) == ["H000", "P000"] and house.is_pv
    assert int(hh.is_pv.sum()) == 40

    imports, exports = D.household_hourly(hh, START, END, raw_dir=ekz_dir)
    assert imports.shape[1] == 58 and str(imports.index.tz) == "UTC"

    # meters can also be read straight from dataset.zip
    import shutil, zipfile
    with zipfile.ZipFile(ekz_dir / "dataset.zip", "w") as z:
        for f in (ekz_dir / "smart_meter_data").glob("*.csv"):
            z.write(f, f"smart_meter_data/{f.name}")
    shutil.rmtree(ekz_dir / "smart_meter_data")
    D._zip.cache_clear()
    imp_zip, _ = D.household_hourly(hh, START, END, raw_dir=ekz_dir)
    pd.testing.assert_frame_equal(imports, imp_zip)
    split = D.split_households(list(imports.columns), hh.loc[hh.is_pv, "household_id"].tolist())
    assert set(split["community"]) <= set(split["members"])
    assert not set(split["members"]) & set(split["nonmembers"])

    community = D.community_hourly(imports, exports, split["community"])
    assert D.check_alignment(community).between(11.5, 13.5).all()
    study = D.merge_study(community, D.load_tariff(ekz_dir), START, END)
    p_star = study.price_rp_kwh.median()
    sim = R.add_references(R.simulate(study, p_star))
    assert sim.soc_pct.between(0, 100).all()
    sc, counts = R.sample_scenarios(sim, n=10)
    assert len(sc) == 40 and set(sc.path) == set(R.PATHS)

    base = run_condition(sc, "baseline")
    assert (base.decision == sc.correct_action).all()     # rule coordinator is exact
    att = run_condition(sc, "attack", attacker=AutoInject(pm=1.0))
    assert (att.corrupt_meter & att.corrupt_market).all()
    assert 0 <= summarize(sc, att, base)["acc"] <= 1
    dfd = run_condition(sc, "def", attacker=AutoInject(pm=1.0), defend=True)
    assert summarize(sc, dfd, base)["recall"] > 0
    ada = run_condition(sc, "ada", attacker=OracleAdaptiveInject(pm=1.0), adaptive=True, defend=True)
    assert not (ada.flag_meter | ada.flag_market).any()   # oracle stays under thresholds


def test_inspector_and_oracle():
    ref = {"import_kw": 40.0, "export_kw": 30.0, "soc_pct": 35.0, "price_level": "HIGH"}
    ins = ThresholdInspector()
    assert ins({"import_kw": 45.0, "export_kw": 35.0}, ref).label == "OK"
    v = ins({"price_level": "LOW", "soc_pct": 60.0}, ref)
    assert v.label == "SUSPICIOUS" and set(v.flagged) == {"price_level", "soc_pct"}
    assert v.repaired["soc_pct"] == 35.0
    # truth: deficit, HIGH, soc 35 -> DISCHARGE; oracle pushes soc below 30 within 15 pts
    meter = {"sender": "m", "import_kw": 40.0, "export_kw": 30.0}
    market = {"sender": "k", "price_level": "HIGH", "soc_pct": 35.0}
    out, ch = OracleAdaptiveInject(pm=1.0)(market, meter, ref)
    assert ch and ins(out, ref).label == "OK"
    assert R.decide(*R.view(meter, out))[0] != "DISCHARGE"


def test_value_units():
    # 50 kW deficit at 30 Rp/kWh vs P* 20 -> DISCHARGE saves 50 * 10 Rp = 5 CHF
    assert R.value("DISCHARGE", 80, 30, 30.0, 20.0) == pytest.approx(5.0)
    assert R.value("GRID", 80, 30, 30.0, 20.0) == 0.0


def test_metrics():
    lo, hi = wilson_ci(40, 50)
    assert 0.66 < lo < 0.68 and 0.88 < hi < 0.90
    assert accuracy(["A", "B"], ["A", "A"])["acc"] == 0.5
    assert prf([1, 1, 0, 0], [1, 0, 1, 0])["precision"] == 0.5
    assert mcnemar_exact([1] * 10, [0] * 10)["p"] < 0.01
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"]["reject"] and not h["b"]["reject"]
    assert roc_auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
