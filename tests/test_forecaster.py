"""Unit and integration tests for voltergeist.forecaster."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from voltergeist import config as C
from voltergeist import forecaster as F
from voltergeist import rules as R
from voltergeist.presim import load_forecast


def _synthetic_hourly(start: str = "2023-12-20", end: str = "2024-02-15", n_hh: int = 6):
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
        load = 0.6 + 0.4 * np.exp(-((local_h - 19) ** 2) / 6) + rng.normal(0, 0.03, len(idx))
        pv = (0.8 + 0.2 * i) * sun + rng.normal(0, 0.02, len(idx))
        imp[hh] = np.clip(load, 0.0, None).astype("float32")
        exp[hh] = np.clip(pv, 0.0, None).astype("float32")
    return pd.DataFrame(imp, index=idx), pd.DataFrame(exp, index=idx), [f"H{i:02d}" for i in range(n_hh)]


def test_make_windows_shapes_weekday_and_nan_drop():
    imp, exp, hhs = _synthetic_hourly(start="2023-12-20", end="2024-01-20", n_hh=3)
    # Inject a NaN in one day of H01 -> must drop windows touching it
    imp.iloc[200, 1] = np.nan

    X, y, hh_ids, days = F.make_windows(imp, exp, hhs + ["MISSING_HH"])
    assert X.shape[1] == F.INPUT_DIM == 343
    assert y.shape[1] == F.OUTPUT_DIM == 48
    assert X.dtype == np.float32 and y.dtype == np.float32
    assert len(X) == len(y) == len(hh_ids) == len(days) > 0
    assert np.isfinite(X).all() and np.isfinite(y).all()
    assert "MISSING_HH" not in set(hh_ids)
    # Fewer windows for H01 than H00 because of the NaN
    assert (hh_ids == "H01").sum() < (hh_ids == "H00").sum()

    # Check weekday one-hot encoding matches target day in local timezone
    for k in (0, len(X) // 2, len(X) - 1):
        dow = pd.Timestamp(days[k]).tz_convert(C.LOCAL_TZ).dayofweek
        onehot = X[k, -7:]
        assert onehot.sum() == pytest.approx(1.0)
        assert onehot[dow] == pytest.approx(1.0)


def test_make_windows_empty():
    imp, exp, hhs = _synthetic_hourly(start="2024-01-01", end="2024-01-05", n_hh=2)
    X, y, hh_ids, days = F.make_windows(imp, exp, hhs)
    assert X.shape == (0, F.INPUT_DIM)
    assert y.shape == (0, F.OUTPUT_DIM)
    assert hh_ids.shape == (0,) and days.shape == (0,)


def test_train_and_checkpoint_roundtrip(tmp_path):
    imp, exp, hhs = _synthetic_hourly(start="2023-12-20", end="2024-02-15", n_hh=4)
    X, y, _, _ = F.make_windows(imp, exp, hhs)
    model, metrics = F.train(X, y, epsilon=None, epochs=3, batch_size=64, device="cpu")

    assert isinstance(model, F.ForecasterMLP)
    assert np.isfinite(metrics["import_mae_kw"]) and np.isfinite(metrics["export_mae_kw"])
    assert metrics["actual_epsilon"] == float("inf")
    assert all(not k.startswith("_module.") for k in model.state_dict())

    path = F.model_path("inf", tmp_path)
    F.save_model(model, path, meta={"eps": "inf"})
    loaded = F.load_model("inf", tmp_path, device="cpu")
    imp_fc, exp_fc = F.forecast(loaded, X[0, :168], X[0, 168:336], imp.index[168], device="cpu")
    assert imp_fc.shape == (24,) and exp_fc.shape == (24,)
    assert (imp_fc >= 0).all() and (exp_fc >= 0).all()


def test_train_dp_sgd_opacus():
    imp, exp, hhs = _synthetic_hourly(start="2023-12-20", end="2024-02-15", n_hh=5)
    X, y, _, _ = F.make_windows(imp, exp, hhs)
    model, metrics = F.train(X, y, epsilon=8.0, epochs=2, batch_size=64, device="cpu")

    assert isinstance(model, F.ForecasterMLP)
    assert all(not k.startswith("_module.") for k in model.state_dict())
    assert np.isfinite(metrics["actual_epsilon"]) and metrics["actual_epsilon"] > 0
    assert np.isfinite(metrics["overall_mae_kw"])


def test_community_forecast_and_presim_integration(tmp_path):
    imp, exp, hhs = _synthetic_hourly(start="2023-12-20", end="2024-02-15", n_hh=4)
    # Introduce a rare missing hour to verify inference imputation
    imp.iloc[300, 0] = np.nan
    X, y, _, _ = F.make_windows(imp, exp, hhs)
    model, _ = F.train(X, y, epsilon=None, epochs=2, batch_size=64, device="cpu")

    target_idx = imp.loc["2024-01-01":].index
    # Deliberately make tail non-multiple of 24 hours (drop 5 hours) to test tail coverage
    short_target = target_idx[:-5]
    fc = F.community_forecast(model, imp.loc[:short_target[-1]], exp.loc[:short_target[-1]],
                              hhs[:3], target_index=short_target, device="cpu")

    assert list(fc.columns) == ["import_fc_kw", "export_fc_kw"]
    assert len(fc) == len(short_target)
    assert fc.index.equals(short_target)
    assert not fc.isna().any().any()
    assert (fc >= 0).all().all()

    csv_path = tmp_path / "forecast_eps_inf.csv"
    fc.to_csv(csv_path, index_label="timestamp")
    loaded_fc = load_forecast(csv_path)
    assert not loaded_fc.isna().any().any()

    # Check compatibility with rules.apply_reference
    sample_idx = short_target[:10]
    sc = pd.DataFrame({
        "scenario_id": range(len(sample_idx)),
        "import_kw": 2.0,
        "export_kw": 1.0,
        "price_level": "HIGH",
        "soc_pct": 50.0,
        "import_ref_kw": 0.0,
        "export_ref_kw": 0.0,
        "soc_ref_pct": 50.0,
        "price_level_ref": "HIGH",
    }, index=sample_idx)
    swapped = R.apply_reference(sc, loaded_fc)
    assert np.allclose(swapped["import_ref_kw"].values, loaded_fc.loc[sample_idx, "import_fc_kw"].values)
    assert np.allclose(swapped["export_ref_kw"].values, loaded_fc.loc[sample_idx, "export_fc_kw"].values)


def test_upsert_mae_rows_idempotent(tmp_path):
    csv_path = tmp_path / "forecaster_mae.csv"
    F._upsert_mae_rows([
        {"eps": "inf", "split": "members_2023", "import_mae_kw": 1.0},
        {"eps": "inf", "split": "members_2024", "import_mae_kw": 1.1},
    ], csv_path)
    F._upsert_mae_rows([
        {"eps": "8", "split": "members_2023", "import_mae_kw": 2.0},
        {"eps": "8", "split": "members_2024", "import_mae_kw": 2.1},
    ], csv_path)
    # Re-running eps="8" and eps="inf" must replace existing rows instead of duplicating
    F._upsert_mae_rows([
        {"eps": "8", "split": "members_2023", "import_mae_kw": 1.8},
        {"eps": "8", "split": "members_2024", "import_mae_kw": 1.9},
    ], csv_path)
    F._upsert_mae_rows([
        {"eps": "inf", "split": "members_2023", "import_mae_kw": 0.9},
        {"eps": "inf", "split": "members_2024", "import_mae_kw": 1.0},
    ], csv_path)

    df = pd.read_csv(csv_path, dtype={"eps": str})
    assert len(df) == 4
    assert set(df["eps"]) == {"inf", "8"}
    assert df.loc[(df["eps"] == "8") & (df["split"] == "members_2023"), "import_mae_kw"].iloc[0] == pytest.approx(1.8)
    assert df.loc[(df["eps"] == "inf") & (df["split"] == "members_2023"), "import_mae_kw"].iloc[0] == pytest.approx(0.9)


def test_cli_main_end_to_end(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    sm_dir = raw_dir / "smart_meter_data"
    sm_dir.mkdir(parents=True)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    res_dir = tmp_path / "results"
    res_dir.mkdir()

    rng = np.random.default_rng(473)
    idx = pd.date_range(
        pd.Timestamp("2023-12-15", tz=C.LOCAL_TZ).tz_convert("UTC") - pd.Timedelta(hours=1),
        (pd.Timestamp("2024-01-20", tz=C.LOCAL_TZ) + pd.Timedelta(days=1)).tz_convert("UTC"),
        freq="15min",
        inclusive="left",
    )
    local_h = (idx.tz_convert(C.LOCAL_TZ).hour + idx.tz_convert(C.LOCAL_TZ).minute / 60).to_numpy(dtype=float)
    sun = np.clip(np.sin((local_h - 6.5) / 13 * np.pi), 0.0, None)

    meta_rows = []
    for i in range(6):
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
        "members": ["obj_O0", "obj_O1", "obj_O2", "obj_O3"],
        "nonmembers": ["obj_O4", "obj_O5"],
        "auxiliary": [],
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
    monkeypatch.setattr(C, "TRAIN_START", "2023-12-15")
    monkeypatch.setattr(C, "TRAIN_END", "2023-12-31")
    monkeypatch.setattr(C, "STUDY_START", "2024-01-01")
    monkeypatch.setattr(C, "STUDY_END", "2024-01-20")
    monkeypatch.setattr(
        sys, "argv",
        ["voltergeist.forecaster", "--eps", "inf", "--epochs", "2", "--batch-size", "32"],
    )

    F.main()

    assert (res_dir / "forecaster_eps_inf.pt").exists()
    mae_path = res_dir / "forecaster_mae.csv"
    assert mae_path.exists()
    mae_df = pd.read_csv(mae_path, dtype={"eps": str})
    assert len(mae_df) == 3
    assert set(mae_df["eps"]) == {"inf"}
    assert set(mae_df["split"]) == {"members_2023", "members_2024", "nonmembers_2024"}

    fc_path = proc_dir / "forecast_eps_inf.csv"
    assert fc_path.exists()
    loaded_fc = load_forecast(fc_path)
    assert len(loaded_fc) == 480
    assert not loaded_fc.isna().any().any()
