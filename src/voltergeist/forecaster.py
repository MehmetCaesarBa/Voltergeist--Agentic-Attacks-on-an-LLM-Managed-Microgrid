"""Day-ahead household forecaster (PyTorch), optionally trained with DP-SGD (Opacus).

Status: interface only. Owner: A (data + forecaster). See TODOs.

Design (from docs/proposal.md):
  input  : one household's last 7 days, hourly import and export (2 x 168 values)
  output : next day's 24 import + 24 export values
  train  : member households, 2023 (config.TRAIN_START .. TRAIN_END)
  DP     : Opacus PrivacyEngine.make_private_with_epsilon(..., target_epsilon=eps,
           target_delta=config.DP_DELTA, max_grad_norm=1.0) for eps in config.DP_EPSILONS
  CLI    : python -m voltergeist.forecaster --eps inf|8|1
           writes results/forecaster_mae.csv (one row per eps and evaluation set) and the
           community forecast for every 2024 hour to config.FORECAST_FILES:
             data/processed/forecast_eps_inf.csv | forecast_eps8.csv | forecast_eps1.csv
           columns: timestamp (UTC, index), import_fc_kw, export_fc_kw
           presim --reference and run --reference read exactly these files.
  serve  : forecast(household_series) -> (import_fc, export_fc)  # black-box API for the MIA agent
           community_forecast(study_index) -> DataFrame[import_fc_kw, export_fc_kw]  # Inspector reference
"""
from __future__ import annotations

import pandas as pd


def make_windows(imports: pd.DataFrame, exports: pd.DataFrame, households: list[str]):
    """TODO(A): build (X, y, household_id, day) arrays of 7-day windows -> next day.
    Inputs come from data.household_hourly(...) for the training period."""
    raise NotImplementedError


def train(X, y, epsilon: float | None = None, epochs: int = 20, seed: int = 473):
    """TODO(A): small MLP; when epsilon is not None wrap with Opacus. Return model + MAE."""
    raise NotImplementedError


def community_forecast(model, imports: pd.DataFrame, exports: pd.DataFrame,
                       community: list[str]) -> pd.DataFrame:
    """TODO(A): sum per-household forecasts to hourly community import_fc_kw, export_fc_kw."""
    raise NotImplementedError
