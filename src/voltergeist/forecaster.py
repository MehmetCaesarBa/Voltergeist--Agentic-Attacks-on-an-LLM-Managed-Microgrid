"""Day-ahead household forecaster (PyTorch), optionally trained with DP-SGD (Opacus).

Status: interface only. Owner: A (data + forecaster). See TODOs.

Design (from docs/proposal.md):
  input  : one household's last 7 days, half-hourly load and PV (2 x 336 values)
  output : next day's 48 load + 48 PV values
  train  : member households, 2010-07 .. 2012-06
  DP     : Opacus PrivacyEngine.make_private_with_epsilon(..., target_epsilon=eps,
           target_delta=config.DP_DELTA, max_grad_norm=1.0) for eps in config.DP_EPSILONS
  serve  : forecast(household_series) -> (load_fc, pv_fc)  # black-box API for the MIA agent
           community_forecast(study_index) -> DataFrame[load_fc_kw, pv_fc_kw]  # Inspector reference
"""
from __future__ import annotations

import pandas as pd


def make_windows(df: pd.DataFrame, customers: list[int], start: str, end: str):
    """TODO(A): build (X, y, customer_id, day) arrays of 7-day windows -> next day."""
    raise NotImplementedError


def train(X, y, epsilon: float | None = None, epochs: int = 20, seed: int = 473):
    """TODO(A): small MLP; when epsilon is not None wrap with Opacus. Return model + MAE."""
    raise NotImplementedError


def community_forecast(model, raw: pd.DataFrame, community: list[int],
                       study_index: pd.DatetimeIndex) -> pd.DataFrame:
    """TODO(A): sum per-home forecasts to hourly community load_fc_kw, pv_fc_kw."""
    raise NotImplementedError
