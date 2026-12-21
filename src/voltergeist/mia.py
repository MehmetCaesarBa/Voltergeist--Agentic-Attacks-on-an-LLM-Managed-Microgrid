"""Membership inference against the forecaster.

Status: interface only. Owner: C (attacks).

Baseline : loss-threshold attack (Yeom et al. 2018). Score = -forecast error of a
           household; threshold calibrated on auxiliary (known non-member) households.
Agentic  : agents.MIA_ATTACKER_SYSTEM agent with tools forecast_error / reference_errors.
Metrics  : metrics.roc_auc, metrics.tpr_at_fpr(fpr=0.10), balanced accuracy.
Units    : household (main), household-day (secondary).
CLI      : python -m voltergeist.mia --eps inf|8|1
           writes results/mia_errors_eps<eps>.csv with columns
             household_id, error, group   (group = member | nonmember | auxiliary)
           and appends one row to results/mia_baseline.csv.
           mia_agent.py (Caesar, task 4.4) reads mia_errors_eps<eps>.csv as is.
"""
from __future__ import annotations


def household_errors(model, imports, exports, households: list[str]) -> dict[str, float]:
    """TODO(C): mean absolute forecast error per household over [start, end]."""
    raise NotImplementedError


def loss_threshold_attack(errors: dict[str, float], aux_errors: dict[str, float],
                          fpr: float = 0.10) -> dict[str, float]:
    """Membership score per household (higher = more likely member)."""
    return {h: -e for h, e in errors.items()}
