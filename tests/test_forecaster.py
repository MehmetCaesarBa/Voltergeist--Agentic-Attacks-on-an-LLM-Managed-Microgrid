"""Unit and integration tests for voltergeist.forecaster."""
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
