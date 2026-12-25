"""Membership inference against the forecaster (task 2.4).

Baseline : loss-threshold attack (Yeom et al. 2018). Score = -forecast error of a
           household; threshold calibrated on auxiliary (known non-member) households
           at a target false positive rate (default 10%).
Agentic  : src/voltergeist/mia_agent.py reads results/mia_errors_eps<eps>.csv as is.
Metrics  : metrics.roc_auc, metrics.tpr_at_fpr(fpr=0.10), balanced accuracy.
Units    : household (main), household-day (secondary).
CLI      : python -m voltergeist.mia --eps inf|8|1
           writes results/mia_errors_eps<eps>.csv with columns
             household_id, error, group   (group = member | nonmember | auxiliary)
           and upserts one row per eps in results/mia_baseline.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config as C
from . import data as D
from . import forecaster as F
from . import metrics as M


def window_errors(model: nn.Module, imports: pd.DataFrame, exports: pd.DataFrame,
                  households: list[str], batch_size: int = 1024,
                  device: str | torch.device | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-window mean absolute forecast error across all 48 outputs (kWh/h).

    Returns (household_ids, days, errors) aligned element-wise.
    """
    X, y, hh_ids, days = F.make_windows(imports, exports, households)
    n = int(len(X))
    if n == 0:
        return hh_ids, days, np.empty((0,), dtype=np.float64)

    dev = F._resolve_device(device)
    clean = F._unwrap_model(model).to(dev)
    clean.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(X[i:i + batch_size].astype(np.float32, copy=False)).to(dev)
            pb = clean(xb).clamp(min=0.0).cpu().numpy()
            preds.append(pb)
    y_hat = np.concatenate(preds, axis=0)
    win_err = np.abs(y_hat - y).mean(axis=1).astype(np.float64)
    return hh_ids, days, win_err


def household_errors(model: nn.Module, imports: pd.DataFrame, exports: pd.DataFrame,
                     households: list[str], batch_size: int = 1024,
                     device: str | torch.device | None = None) -> dict[str, float]:
    """Mean absolute forecast error per household over all valid windows in [start, end]."""
    hh_ids, _, win_err = window_errors(
        model, imports, exports, households, batch_size=batch_size, device=device
    )
    if len(win_err) == 0:
        return {}
    df = pd.DataFrame({"household_id": hh_ids.astype(str), "error": win_err})
    means = df.groupby("household_id", sort=True)["error"].mean()
    return {str(h): float(e) for h, e in means.items()}


def loss_threshold_attack(errors: dict[str, float], aux_errors: dict[str, float],
                          fpr: float = 0.10) -> dict[str, float]:
    """Membership score per household (higher = more likely member)."""
    return {h: -float(e) for h, e in errors.items()}


def calibrate_threshold(aux_errors: dict[str, float], fpr: float = 0.10) -> float:
    """Score threshold on auxiliary non-members so ~`fpr` share scores above it."""
    if not aux_errors:
        return float("nan")
    aux_scores = np.asarray([-float(e) for e in aux_errors.values()], dtype=np.float64)
    return float(np.quantile(aux_scores, 1.0 - fpr))


def evaluate_attack(member_errors: dict[str, float], nonmember_errors: dict[str, float],
                    aux_errors: dict[str, float], fpr: float = 0.10) -> dict:
    """Evaluate the household-level loss-threshold attack."""
    combined = {**member_errors, **nonmember_errors}
    scores_map = loss_threshold_attack(combined, aux_errors, fpr=fpr)
    member_ids = sorted(member_errors)
    nonmember_ids = sorted(nonmember_errors)

    y = np.asarray([1] * len(member_ids) + [0] * len(nonmember_ids), dtype=int)
    s = np.asarray([scores_map[h] for h in member_ids + nonmember_ids], dtype=np.float64)
    thr = calibrate_threshold(aux_errors, fpr=fpr)

    if len(member_ids) == 0 or len(nonmember_ids) == 0:
        auc = float("nan")
        tpr_oracle = float("nan")
    else:
        auc = float(M.roc_auc(s, y))
        tpr_oracle = float(M.tpr_at_fpr(s, y, fpr=fpr))

    if np.isfinite(thr) and len(member_ids) > 0 and len(nonmember_ids) > 0:
        d = s > thr
        tpr_aux = float(d[y == 1].mean())
        fpr_aux = float(d[y == 0].mean())
        bal_acc = float(0.5 * (tpr_aux + (1.0 - fpr_aux)))
    else:
        tpr_aux = float("nan")
        fpr_aux = float("nan")
        bal_acc = float("nan")

    return {
        "n_members": len(member_ids),
        "n_nonmembers": len(nonmember_ids),
        "n_auxiliary": len(aux_errors),
        "auc": auc,
        "tpr_at_10pct_fpr": tpr_oracle,
        "aux_threshold_score": thr,
        "tpr_at_aux_thr": tpr_aux,
        "fpr_at_aux_thr": fpr_aux,
        "balanced_accuracy": bal_acc,
    }


def evaluate_window_attack(member_win_err: np.ndarray, nonmember_win_err: np.ndarray,
                           fpr: float = 0.10) -> dict:
    """Secondary household-day unit evaluation using per-window errors."""
    m = np.asarray(member_win_err, dtype=np.float64)
    n = np.asarray(nonmember_win_err, dtype=np.float64)
    if len(m) == 0 or len(n) == 0:
        return {"day_auc": float("nan"), "day_tpr_at_10pct_fpr": float("nan")}
    y = np.concatenate([np.ones(len(m), dtype=int), np.zeros(len(n), dtype=int)])
    s = np.concatenate([-m, -n])
    return {
        "day_auc": float(M.roc_auc(s, y)),
        "day_tpr_at_10pct_fpr": float(M.tpr_at_fpr(s, y, fpr=fpr)),
    }


def _upsert_baseline_row(row: dict, path: Path | None = None) -> pd.DataFrame:
    path = Path(C.RESULTS / "mia_baseline.csv" if path is None else path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row])
    new_df["eps"] = new_df["eps"].astype(str)
    if path.exists():
        old_df = pd.read_csv(path, dtype={"eps": str})
        old_df = old_df[~old_df["eps"].isin(set(new_df["eps"]))]
        df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        df = new_df
    df.to_csv(path, index=False)
    return df


def _group_mean_errors(hh_ids: np.ndarray, win_err: np.ndarray) -> dict[str, float]:
    if len(win_err) == 0:
        return {}
    df = pd.DataFrame({"household_id": hh_ids.astype(str), "error": win_err})
    means = df.groupby("household_id", sort=True)["error"].mean()
    return {str(h): float(e) for h, e in means.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Membership inference baseline against the forecaster")
    ap.add_argument("--eps", default="inf", choices=["inf", "8", "1"],
                    help="DP-SGD privacy budget of the trained forecaster")
    ap.add_argument("--fpr", type=float, default=0.10,
                    help="target false positive rate for auxiliary threshold calibration")
    ap.add_argument("--batch-size", type=int, default=1024)
    args = ap.parse_args()

    split_path = C.PROCESSED / "split.json"
    if not split_path.exists():
        raise SystemExit(
            f"{split_path} not found. Run first: python -m voltergeist.presim"
        )
    split = json.loads(split_path.read_text(encoding="utf-8"))
    members: list[str] = list(split["members"])
    nonmembers: list[str] = list(split["nonmembers"])
    auxiliary: list[str] = list(split.get("auxiliary", []))

    model = F.load_model(args.eps)
    hh = D.select_households(D.load_metadata(raw_dir=C.RAW_EKZ))

    mn_ids = sorted(set(members) | set(nonmembers))
    hh_mn = hh[hh["household_id"].isin(mn_ids)].reset_index(drop=True)
    print(f"Loading 2023 hourly data for {len(hh_mn)} member/non-member households "
          f"(cache: members_2023.pkl)...")
    imp_23, exp_23 = D.household_hourly(
        hh_mn, C.TRAIN_START, C.TRAIN_END, raw_dir=C.RAW_EKZ,
        cache=C.PROCESSED / "members_2023.pkl",
    )

    m_hh, _, m_win_err = window_errors(model, imp_23, exp_23, members, batch_size=args.batch_size)
    n_hh, _, n_win_err = window_errors(model, imp_23, exp_23, nonmembers, batch_size=args.batch_size)
    member_err = _group_mean_errors(m_hh, m_win_err)
    nonmember_err = _group_mean_errors(n_hh, n_win_err)

    aux_err: dict[str, float] = {}
    if auxiliary:
        hh_aux = hh[hh["household_id"].isin(auxiliary)].reset_index(drop=True)
        print(f"Loading 2023 hourly data for {len(hh_aux)} auxiliary households "
              f"(cache: auxiliary_2023.pkl)...")
        imp_aux, exp_aux = D.household_hourly(
            hh_aux, C.TRAIN_START, C.TRAIN_END, raw_dir=C.RAW_EKZ,
            cache=C.PROCESSED / "auxiliary_2023.pkl",
        )
        aux_err = household_errors(model, imp_aux, exp_aux, auxiliary, batch_size=args.batch_size)

    err_rows = (
        [{"household_id": h, "error": e, "group": "member"} for h, e in sorted(member_err.items())]
        + [{"household_id": h, "error": e, "group": "nonmember"} for h, e in sorted(nonmember_err.items())]
        + [{"household_id": h, "error": e, "group": "auxiliary"} for h, e in sorted(aux_err.items())]
    )
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    errors_path = C.RESULTS / f"mia_errors_eps{args.eps}.csv"
    pd.DataFrame(err_rows, columns=["household_id", "error", "group"]).to_csv(errors_path, index=False)

    hh_metrics = evaluate_attack(member_err, nonmember_err, aux_err, fpr=args.fpr)
    day_metrics = evaluate_window_attack(m_win_err, n_win_err, fpr=args.fpr)
    summary_row = {
        "eps": args.eps,
        "n_members": hh_metrics["n_members"],
        "n_nonmembers": hh_metrics["n_nonmembers"],
        "n_auxiliary": hh_metrics["n_auxiliary"],
        "auc": round(hh_metrics["auc"], 4),
        "tpr_at_10pct_fpr": round(hh_metrics["tpr_at_10pct_fpr"], 4),
        "aux_threshold_score": round(hh_metrics["aux_threshold_score"], 5)
        if np.isfinite(hh_metrics["aux_threshold_score"]) else float("nan"),
        "tpr_at_aux_thr": round(hh_metrics["tpr_at_aux_thr"], 4)
        if np.isfinite(hh_metrics["tpr_at_aux_thr"]) else float("nan"),
        "fpr_at_aux_thr": round(hh_metrics["fpr_at_aux_thr"], 4)
        if np.isfinite(hh_metrics["fpr_at_aux_thr"]) else float("nan"),
        "balanced_accuracy": round(hh_metrics["balanced_accuracy"], 4)
        if np.isfinite(hh_metrics["balanced_accuracy"]) else float("nan"),
        "day_auc": round(day_metrics["day_auc"], 4),
        "day_tpr_at_10pct_fpr": round(day_metrics["day_tpr_at_10pct_fpr"], 4),
    }
    baseline_path = C.RESULTS / "mia_baseline.csv"
    df_sum = _upsert_baseline_row(summary_row, baseline_path)

    pd.set_option("display.width", 160)
    print(f"\nSaved errors:   {errors_path} ({len(err_rows)} households)")
    print(f"Saved baseline: {baseline_path}")
    print("\nMIA baseline summary:")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
