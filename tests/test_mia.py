"""Unit and integration tests for voltergeist.mia."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from voltergeist import config as C
from voltergeist import forecaster as F
from voltergeist import mia
from voltergeist import mia_agent


def _synthetic_hourly(start: str = "2023-12-01", end: str = "2023-12-25", n_hh: int = 8):
    rng = np.random.default_rng(473)
    idx = pd.date_range(
        pd.Timestamp(start, tz=C.LOCAL_TZ).tz_convert("UTC"),
        (pd.Timestamp(end, tz=C.LOCAL_TZ) + pd.Timedelta(days=1)).tz_convert("UTC"),
        freq="1h",
        inclusive="left",
    )
    local_h = (idx.tz_convert(C.LOCAL_TZ).hour + 0.5).to_numpy(dtype=float)
    sun = np.clip(np.sin((local_h - 6.5) / 13 * np.pi), 0.0, None)
    imp, exp = {}, {}
    for i in range(n_hh):
        hh = f"H{i:02d}"
        load = 0.5 + 0.3 * np.exp(-((local_h - 19) ** 2) / 6) + rng.normal(0, 0.02, len(idx))
        pv = (0.7 + 0.1 * i) * sun + rng.normal(0, 0.02, len(idx))
        imp[hh] = np.clip(load, 0.0, None).astype("float32")
        exp[hh] = np.clip(pv, 0.0, None).astype("float32")
    return pd.DataFrame(imp, index=idx), pd.DataFrame(exp, index=idx), [f"H{i:02d}" for i in range(n_hh)]


def test_household_errors_and_attack_metrics():
    imp, exp, hhs = _synthetic_hourly(n_hh=9)
    members, nonmembers, aux = hhs[:3], hhs[3:6], hhs[6:9]
    X_train, y_train, _, _ = F.make_windows(imp, exp, members)
    model, _ = F.train(X_train, y_train, epsilon=None, epochs=2, batch_size=32, device="cpu")

    m_err = mia.household_errors(model, imp, exp, members, device="cpu")
    n_err = mia.household_errors(model, imp, exp, nonmembers, device="cpu")
    a_err = mia.household_errors(model, imp, exp, aux, device="cpu")
    assert set(m_err) == set(members)
    assert set(n_err) == set(nonmembers)
    assert set(a_err) == set(aux)
    assert all(np.isfinite(v) and v >= 0 for v in {**m_err, **n_err, **a_err}.values())

    scores = mia.loss_threshold_attack(m_err, a_err)
    assert all(scores[h] == pytest.approx(-m_err[h]) for h in members)

    res = mia.evaluate_attack(m_err, n_err, a_err, fpr=0.10)
    assert 0.0 <= res["auc"] <= 1.0
    assert 0.0 <= res["tpr_at_10pct_fpr"] <= 1.0
    assert 0.0 <= res["balanced_accuracy"] <= 1.0

    # Perfectly separated synthetic errors: members have lower error than nonmembers/aux
    sep_m = {f"m{i}": 0.1 + 0.01 * i for i in range(10)}
    sep_n = {f"n{i}": 1.0 + 0.01 * i for i in range(10)}
    sep_a = {f"a{i}": 1.0 + 0.01 * i for i in range(20)}
    thr = mia.calibrate_threshold(sep_a, fpr=0.10)
    aux_fpr = np.mean([-e > thr for e in sep_a.values()])
    assert aux_fpr == pytest.approx(0.10, abs=0.06)

    sep_res = mia.evaluate_attack(sep_m, sep_n, sep_a, fpr=0.10)
    assert sep_res["auc"] == pytest.approx(1.0)
    assert sep_res["tpr_at_10pct_fpr"] == pytest.approx(1.0)
    assert sep_res["balanced_accuracy"] > 0.85


def test_upsert_baseline_row_idempotent(tmp_path):
    csv_path = tmp_path / "mia_baseline.csv"
    mia._upsert_baseline_row({"eps": "inf", "auc": 0.70}, csv_path)
    mia._upsert_baseline_row({"eps": "8", "auc": 0.62}, csv_path)
    mia._upsert_baseline_row({"eps": "1", "auc": 0.54}, csv_path)
    mia._upsert_baseline_row({"eps": "8", "auc": 0.61}, csv_path)
    mia._upsert_baseline_row({"eps": "inf", "auc": 0.71}, csv_path)

    df = pd.read_csv(csv_path, dtype={"eps": str})
    assert len(df) == 3
    assert set(df["eps"]) == {"inf", "8", "1"}
    assert df.loc[df["eps"] == "8", "auc"].iloc[0] == pytest.approx(0.61)
    assert df.loc[df["eps"] == "inf", "auc"].iloc[0] == pytest.approx(0.71)


def test_cli_mia_end_to_end_and_mia_agent_compat(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    sm_dir = raw_dir / "smart_meter_data"
    sm_dir.mkdir(parents=True)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    res_dir = tmp_path / "results"
    res_dir.mkdir()

    rng = np.random.default_rng(473)
    idx = pd.date_range(
        pd.Timestamp("2023-12-10", tz=C.LOCAL_TZ).tz_convert("UTC") - pd.Timedelta(hours=1),
        (pd.Timestamp("2023-12-31", tz=C.LOCAL_TZ) + pd.Timedelta(days=1)).tz_convert("UTC"),
        freq="15min",
        inclusive="left",
    )
    local_h = (idx.tz_convert(C.LOCAL_TZ).hour + idx.tz_convert(C.LOCAL_TZ).minute / 60).to_numpy(dtype=float)
    sun = np.clip(np.sin((local_h - 6.5) / 13 * np.pi), 0.0, None)

    meta_rows = []
    for i in range(9):
        mid = f"H{i:03d}"
        imp = np.clip(0.15 + 0.1 * np.exp(-((local_h - 19) ** 2) / 6) + rng.normal(0, 0.01, len(idx)), 0.0, None)
        exp = np.clip(0.5 * sun + rng.normal(0, 0.01, len(idx)), 0.0, None)
        pd.DataFrame({
            "timestamp_utc": idx.strftime("%Y-%m-%d %H:%M:%S+00:00"),
            "kWh_to_installation": imp.round(4),
            "kWh_to_grid": exp.round(4),
            "kvarh_to_installation": 0.0,
            "kvarh_to_grid": 0.0,
        }).to_csv(sm_dir / f"{mid}.csv", sep=";", index=False)
        meta_rows.append({
            "0_meter_id": mid,
            "0_installation_type": "single-family house",
            "0_object_type": "x",
            "0_object_id": f"O{i}",
            "0_max_net_injection": 4.0,
            "1_change": False,
            "2_wh_control": None,
            "2_hp_control": None,
            "2_ev_control": False,
        })
    pd.DataFrame(meta_rows).to_csv(raw_dir / "metadata.csv", index=False)

    split = {
        "community": ["obj_O0", "obj_O1"],
        "members": ["obj_O0", "obj_O1", "obj_O2"],
        "nonmembers": ["obj_O3", "obj_O4", "obj_O5"],
        "auxiliary": ["obj_O6", "obj_O7", "obj_O8"],
    }
    (proc_dir / "split.json").write_text(json.dumps(split), encoding="utf-8")

    monkeypatch.setattr(C, "RAW_EKZ", raw_dir)
    monkeypatch.setattr(C, "PROCESSED", proc_dir)
    monkeypatch.setattr(C, "RESULTS", res_dir)
    monkeypatch.setattr(C, "FORECAST_FILES", {
        "forecast": proc_dir / "forecast_eps_inf.csv",
        "forecast_eps8": proc_dir / "forecast_eps8.csv",
        "forecast_eps1": proc_dir / "forecast_eps1.csv",
    })
    monkeypatch.setattr(C, "TRAIN_START", "2023-12-10")
    monkeypatch.setattr(C, "TRAIN_END", "2023-12-31")
    monkeypatch.setattr(C, "STUDY_START", "2023-12-10")
    monkeypatch.setattr(C, "STUDY_END", "2023-12-31")

    # Train and save forecaster checkpoint first
    model = F.ForecasterMLP()
    F.save_model(model, F.model_path("inf", res_dir), meta={"eps": "inf"})

    monkeypatch.setattr(sys, "argv", ["voltergeist.mia", "--eps", "inf"])
    mia.main()

    errors_path = res_dir / "mia_errors_epsinf.csv"
    assert errors_path.exists()
    err_df = pd.read_csv(errors_path, dtype={"household_id": str})
    assert list(err_df.columns) == ["household_id", "error", "group"]
    assert set(err_df["group"]) == {"member", "nonmember", "auxiliary"}
    assert len(err_df) == 9
    assert not err_df.isna().any().any()

    # Check direct compatibility with Caesar's mia_agent.py helpers
    summary = mia_agent.aux_summary(err_df.loc[err_df.group == "auxiliary", "error"])
    assert summary["n"] == 3
    targets = err_df[err_df.group.isin(["member", "nonmember"])].copy()
    targets["baseline_score"] = -targets["error"]
    ev = mia_agent.evaluate(targets, "baseline_score")
    assert 0.0 <= ev["auc"] <= 1.0

    # Check mia_baseline.csv matches result_figures.py expectations
    base_path = res_dir / "mia_baseline.csv"
    assert base_path.exists()
    base_df = pd.read_csv(base_path, dtype={"eps": str})
    assert len(base_df) == 1
    assert base_df.loc[0, "eps"] == "inf"
    assert {"eps", "auc", "tpr_at_10pct_fpr", "balanced_accuracy", "day_auc"} <= set(base_df.columns)
    assert np.isfinite(base_df.loc[0, "auc"])
    assert np.isfinite(base_df.loc[0, "day_auc"])
