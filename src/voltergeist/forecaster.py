"""Day-ahead household forecaster (PyTorch), optionally trained with DP-SGD (Opacus).

Design (from docs/proposal.md and docs/Voltergeist plan and schedule.docx):
  input  : one household's last 7 days, hourly import and export (2 x 168 values)
           plus a 7-dim local weekday one-hot vector (343 inputs total)
  output : next day's 24 import + 24 export values (48 outputs total)
  model  : MLP 343 -> 256 -> 256 -> 48 with ReLU (no BatchNorm or Dropout)
  train  : member households, 2023 (config.TRAIN_START .. TRAIN_END)
  DP     : Opacus PrivacyEngine.make_private_with_epsilon(..., target_epsilon=eps,
           target_delta=config.DP_DELTA, max_grad_norm=1.0) for eps in config.DP_EPSILONS
           Note: Opacus protects single 7-day training windows, not whole households.
  CLI    : python -m voltergeist.forecaster --eps inf|8|1
           writes results/forecaster_mae.csv (one row per eps and evaluation set),
           saves the model to results/forecaster_eps_<eps>.pt (or eps<eps>.pt), and
           writes the 2024 community forecast to config.FORECAST_FILES:
             data/processed/forecast_eps_inf.csv | forecast_eps8.csv | forecast_eps1.csv
           columns: timestamp (UTC, index), import_fc_kw, export_fc_kw
           presim --reference and run --reference read exactly these files.
  serve  : forecast(model, import_7d, export_7d, target_ts) -> (import_fc, export_fc)
           community_forecast(model, imports, exports, community) -> DataFrame
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config as C
from . import data as D

LOOKBACK_HOURS = 168
HORIZON_HOURS = 24
WEEKDAY_DIM = 7
INPUT_DIM = 2 * LOOKBACK_HOURS + WEEKDAY_DIM   # 343
OUTPUT_DIM = 2 * HORIZON_HOURS                 # 48
HIDDEN_DIM = 256

EPS_TO_FORECAST_KEY = {
    "inf": "forecast",
    "8": "forecast_eps8",
    "1": "forecast_eps1",
}


class ForecasterMLP(nn.Module):
    """Plain ReLU MLP (no BatchNorm/Dropout) so Opacus can wrap it cleanly."""

    def __init__(self, input_dim: int = INPUT_DIM, hidden_dim: int = HIDDEN_DIM,
                 output_dim: int = OUTPUT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def eps_tag(epsilon: float | None) -> str:
    """Canonical string label for privacy budget: None -> 'inf', 8.0 -> '8', 1.0 -> '1'."""
    if epsilon is None:
        return "inf"
    return f"{float(epsilon):g}"


def model_path(eps: str, results_dir: Path | None = None) -> Path:
    """Checkpoint path under results/ for a given epsilon tag."""
    results_dir = Path(C.RESULTS if results_dir is None else results_dir)
    if eps == "inf":
        return results_dir / "forecaster_eps_inf.pt"
    return results_dir / f"forecaster_eps{eps}.pt"


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model._module if hasattr(model, "_module") else model


def _resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _weekday_onehot(ts: pd.Timestamp) -> np.ndarray:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    dow = t.tz_convert(C.LOCAL_TZ).dayofweek
    vec = np.zeros(WEEKDAY_DIM, dtype=np.float32)
    vec[dow] = 1.0
    return vec


def _align_frames(imports: pd.DataFrame, exports: pd.DataFrame,
                  households: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    keep = [h for h in households if h in imports.columns and h in exports.columns]
    idx = imports.index.intersection(exports.index).sort_values()
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
        imp = imports.copy()
        exp = exports.copy()
        imp.index = imp.index.tz_localize("UTC")
        exp.index = exp.index.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
        imp = imports.copy()
        exp = exports.copy()
        imp.index = imp.index.tz_convert("UTC")
        exp.index = exp.index.tz_convert("UTC")
    return imp.reindex(index=idx, columns=keep), exp.reindex(index=idx, columns=keep), keep


def save_model(model: nn.Module, path: Path | str, meta: dict | None = None) -> Path:
    """Save unwrapped ForecasterMLP state_dict and optional metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _unwrap_model(model)
    state = {k: v.detach().cpu() for k, v in clean.state_dict().items()}
    torch.save({"state_dict": state, "meta": meta or {}}, path)
    return path


def load_model(eps: str, results_dir: Path | None = None,
               device: str | torch.device | None = None) -> ForecasterMLP:
    """Load a saved ForecasterMLP checkpoint for reuse (e.g. by mia.py)."""
    path = model_path(eps, results_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Forecaster checkpoint not found at {path}. "
            f"Run: python -m voltergeist.forecaster --eps {eps}"
        )
    dev = _resolve_device(device)
    payload = torch.load(path, map_location=dev, weights_only=True)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    model = ForecasterMLP().to(dev)
    model.load_state_dict(state)
    model.eval()
    return model


def make_windows(imports: pd.DataFrame, exports: pd.DataFrame, households: list[str]
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (X, y, household_id, day) arrays of 7-day windows -> next day.

    Each window uses 168 hourly import values, 168 hourly export values, and a
    7-dim local weekday one-hot vector (343 features) to predict the next 24
    import and 24 export values (48 targets). Windows with any non-finite value
    are dropped.
    """
    imp_df, exp_df, keep = _align_frames(imports, exports, households)
    idx = imp_df.index
    n_hours = len(idx)
    positions = list(range(LOOKBACK_HOURS, n_hours - HORIZON_HOURS + 1, HORIZON_HOURS))

    if not keep or not positions:
        return (
            np.empty((0, INPUT_DIM), dtype=np.float32),
            np.empty((0, OUTPUT_DIM), dtype=np.float32),
            np.empty((0,), dtype=object),
            np.empty((0,), dtype=object),
        )

    imp_vals = imp_df.to_numpy(dtype=np.float32)   # (n_hours, n_hh)
    exp_vals = exp_df.to_numpy(dtype=np.float32)   # (n_hours, n_hh)
    n_hh = len(keep)
    n_pos = len(positions)
    hh_arr = np.asarray(keep, dtype=object)

    # Precompute target timestamps and local weekday one-hots once for all households
    target_days = np.asarray([idx[p] for p in positions], dtype=object)
    weekdays = np.stack([_weekday_onehot(ts) for ts in target_days], axis=0)  # (n_pos, 7)

    # Slice windows across all households: (n_pos, n_hh, window_len)
    imp_in = np.stack([imp_vals[p - LOOKBACK_HOURS:p].T for p in positions], axis=0)
    exp_in = np.stack([exp_vals[p - LOOKBACK_HOURS:p].T for p in positions], axis=0)
    imp_out = np.stack([imp_vals[p:p + HORIZON_HOURS].T for p in positions], axis=0)
    exp_out = np.stack([exp_vals[p:p + HORIZON_HOURS].T for p in positions], axis=0)
    wd_bcast = np.broadcast_to(weekdays[:, None, :], (n_pos, n_hh, WEEKDAY_DIM))

    X = np.concatenate([imp_in, exp_in, wd_bcast], axis=2).reshape(n_pos * n_hh, INPUT_DIM)
    y = np.concatenate([imp_out, exp_out], axis=2).reshape(n_pos * n_hh, OUTPUT_DIM)
    hh_ids = np.tile(hh_arr, n_pos)
    days = np.repeat(target_days, n_hh)

    valid = np.isfinite(X).all(axis=1) & np.isfinite(y).all(axis=1)
    return (
        X[valid].astype(np.float32, copy=False),
        y[valid].astype(np.float32, copy=False),
        hh_ids[valid],
        days[valid],
    )


def evaluate_windows(model: nn.Module, X: np.ndarray, y: np.ndarray,
                     batch_size: int = 1024,
                     device: str | torch.device | None = None) -> dict:
    """Compute import/export/overall MAE vs. the same-hour-yesterday baseline."""
    n = int(len(X))
    if n == 0:
        return {
            "n_windows": 0,
            "import_mae_kw": float("nan"),
            "export_mae_kw": float("nan"),
            "overall_mae_kw": float("nan"),
            "naive_import_mae_kw": float("nan"),
            "naive_export_mae_kw": float("nan"),
            "naive_overall_mae_kw": float("nan"),
        }

    dev = _resolve_device(device)
    clean = _unwrap_model(model).to(dev)
    clean.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(X[i:i + batch_size].astype(np.float32, copy=False)).to(dev)
            pb = clean(xb).clamp(min=0.0).cpu().numpy()
            preds.append(pb)
    y_hat = np.concatenate(preds, axis=0)

    imp_err = np.abs(y_hat[:, :HORIZON_HOURS] - y[:, :HORIZON_HOURS])
    exp_err = np.abs(y_hat[:, HORIZON_HOURS:] - y[:, HORIZON_HOURS:])

    # Same hour yesterday: last 24 hours of each 168-hour lookback block
    naive_imp = X[:, LOOKBACK_HOURS - HORIZON_HOURS:LOOKBACK_HOURS]
    naive_exp = X[:, 2 * LOOKBACK_HOURS - HORIZON_HOURS:2 * LOOKBACK_HOURS]
    naive_imp_err = np.abs(naive_imp - y[:, :HORIZON_HOURS])
    naive_exp_err = np.abs(naive_exp - y[:, HORIZON_HOURS:])

    return {
        "n_windows": n,
        "import_mae_kw": float(imp_err.mean()),
        "export_mae_kw": float(exp_err.mean()),
        "overall_mae_kw": float(0.5 * (imp_err.mean() + exp_err.mean())),
        "naive_import_mae_kw": float(naive_imp_err.mean()),
        "naive_export_mae_kw": float(naive_exp_err.mean()),
        "naive_overall_mae_kw": float(0.5 * (naive_imp_err.mean() + naive_exp_err.mean())),
    }


def train(X: np.ndarray, y: np.ndarray, epsilon: float | None = None,
          epochs: int = 20, seed: int = C.SEED, batch_size: int = 512,
          lr: float = 1e-3, max_grad_norm: float = 1.0,
          device: str | torch.device | None = None) -> tuple[ForecasterMLP, dict]:
    """Train the MLP forecaster; wrap with Opacus DP-SGD when epsilon is given."""
    if len(X) == 0:
        raise ValueError("Cannot train forecaster on zero windows.")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = _resolve_device(device)
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)

    ds = TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)

    model: nn.Module = ForecasterMLP().to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()

    privacy_engine = None
    if epsilon is not None:
        from opacus import PrivacyEngine

        privacy_engine = PrivacyEngine()
        model, optimizer, loader = privacy_engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            data_loader=loader,
            epochs=epochs,
            target_epsilon=float(epsilon),
            target_delta=C.DP_DELTA,
            max_grad_norm=max_grad_norm,
        )

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            if len(xb) == 0:   # Opacus Poisson sampling can yield an empty batch on small data
                continue
            xb = xb.to(dev)
            yb = yb.to(dev)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    clean_model: ForecasterMLP = _unwrap_model(model).cpu()  # type: ignore[assignment]
    clean_model.eval()
    actual_eps = (
        float(privacy_engine.get_epsilon(delta=C.DP_DELTA))
        if privacy_engine is not None
        else float("inf")
    )
    metrics = evaluate_windows(clean_model, X_arr, y_arr, device="cpu")
    metrics["actual_epsilon"] = actual_eps
    return clean_model, metrics


def forecast(model: nn.Module, import_7d, export_7d, target_ts: pd.Timestamp,
             device: str | torch.device | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Black-box single-household 24-hour forecast from the previous 168 hours."""
    imp = np.asarray(import_7d, dtype=np.float32)
    exp = np.asarray(export_7d, dtype=np.float32)
    if imp.shape != (LOOKBACK_HOURS,) or exp.shape != (LOOKBACK_HOURS,):
        raise ValueError(
            f"Expected 168-hour arrays, got {imp.shape} and {exp.shape}."
        )
    x = np.concatenate([imp, exp, _weekday_onehot(target_ts)])[None, :]
    dev = _resolve_device(device)
    clean = _unwrap_model(model).to(dev)
    clean.eval()
    with torch.no_grad():
        pred = clean(torch.from_numpy(x).to(dev)).clamp(min=0.0).cpu().numpy()[0]
    return pred[:HORIZON_HOURS], pred[HORIZON_HOURS:]


def community_forecast(model: nn.Module, imports: pd.DataFrame, exports: pd.DataFrame,
                       community: list[str],
                       target_index: pd.DatetimeIndex | None = None,
                       batch_size: int = 1024,
                       device: str | torch.device | None = None) -> pd.DataFrame:
    """Sum per-household 24-hour forecasts into hourly community import/export kW."""
    imp_df, exp_df, keep = _align_frames(imports, exports, community)
    if not keep:
        raise ValueError("No community households found in imports/exports.")
    idx = imp_df.index
    n_hours = len(idx)
    if n_hours < LOOKBACK_HOURS + HORIZON_HOURS:
        raise ValueError(
            f"Need at least {LOOKBACK_HOURS + HORIZON_HOURS} hourly rows for "
            f"community_forecast, got {n_hours}."
        )

    # Fill rare missing meter hours so inference produces a complete reference series.
    imp_vals = imp_df.ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
    exp_vals = exp_df.ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)

    positions = list(range(LOOKBACK_HOURS, n_hours - HORIZON_HOURS + 1, HORIZON_HOURS))
    tail_pos = n_hours - HORIZON_HOURS
    if positions[-1] + HORIZON_HOURS < n_hours:
        positions.append(tail_pos)

    n_hh = len(keep)
    n_pos = len(positions)
    weekdays = np.stack([_weekday_onehot(idx[p]) for p in positions], axis=0)
    imp_in = np.stack([imp_vals[p - LOOKBACK_HOURS:p].T for p in positions], axis=0)
    exp_in = np.stack([exp_vals[p - LOOKBACK_HOURS:p].T for p in positions], axis=0)
    wd_bcast = np.broadcast_to(weekdays[:, None, :], (n_pos, n_hh, WEEKDAY_DIM))
    X = np.concatenate([imp_in, exp_in, wd_bcast], axis=2).reshape(n_pos * n_hh, INPUT_DIM)

    dev = _resolve_device(device)
    clean = _unwrap_model(model).to(dev)
    clean.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(dev)
            preds.append(clean(xb).clamp(min=0.0).cpu().numpy())
    y_hat = np.concatenate(preds, axis=0).reshape(n_pos, n_hh, OUTPUT_DIM)

    imp_sum = np.full(n_hours, np.nan, dtype=np.float64)
    exp_sum = np.full(n_hours, np.nan, dtype=np.float64)
    for j, p in enumerate(positions):
        imp_blk = y_hat[j, :, :HORIZON_HOURS].sum(axis=0)
        exp_blk = y_hat[j, :, HORIZON_HOURS:].sum(axis=0)
        # For the final overlapping window, only fill hours not yet covered.
        if j == len(positions) - 1 and j > 0 and p < positions[j - 1] + HORIZON_HOURS:
            start_offset = (positions[j - 1] + HORIZON_HOURS) - p
            imp_sum[p + start_offset:p + HORIZON_HOURS] = imp_blk[start_offset:]
            exp_sum[p + start_offset:p + HORIZON_HOURS] = exp_blk[start_offset:]
        else:
            imp_sum[p:p + HORIZON_HOURS] = imp_blk
            exp_sum[p:p + HORIZON_HOURS] = exp_blk

    out = pd.DataFrame(
        {"import_fc_kw": imp_sum, "export_fc_kw": exp_sum},
        index=idx,
    )
    out.index.name = "timestamp"
    if target_index is not None:
        tgt = pd.DatetimeIndex(target_index)
        tgt = tgt.tz_localize("UTC") if tgt.tz is None else tgt.tz_convert("UTC")
        out = out.reindex(tgt)
        out.index.name = "timestamp"
    return out


def _upsert_mae_rows(rows: list[dict], path: Path | None = None) -> pd.DataFrame:
    path = Path(C.RESULTS / "forecaster_mae.csv" if path is None else path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    new_df["eps"] = new_df["eps"].astype(str)
    if path.exists():
        old_df = pd.read_csv(path, dtype={"eps": str})
        eps_vals = set(new_df["eps"])
        old_df = old_df[~old_df["eps"].isin(eps_vals)]
        df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        df = new_df
    df.to_csv(path, index=False)
    return df


def _filter_by_days(X: np.ndarray, y: np.ndarray, days: np.ndarray,
                    target_index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    if len(days) == 0:
        return X, y
    day_set = set(target_index.tz_convert("UTC") if target_index.tz is not None
                  else target_index.tz_localize("UTC"))
    mask = np.asarray([pd.Timestamp(d).tz_convert("UTC") in day_set for d in days], dtype=bool)
    return X[mask], y[mask]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eps", default="inf", choices=["inf", "8", "1"],
                    help="DP-SGD privacy budget (inf = no differential privacy)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    split_path = C.PROCESSED / "split.json"
    if not split_path.exists():
        raise SystemExit(
            f"{split_path} not found. Run first: python -m voltergeist.presim"
        )
    split = json.loads(split_path.read_text(encoding="utf-8"))
    members: list[str] = list(split["members"])
    nonmembers: list[str] = list(split["nonmembers"])
    community: list[str] = list(split["community"])
    target_hhs = sorted(set(members) | set(nonmembers) | set(community))

    hh = D.select_households(D.load_metadata(raw_dir=C.RAW_EKZ))
    hh_sub = hh[hh["household_id"].isin(target_hhs)].reset_index(drop=True)

    print(f"Loading 2023 hourly data for {len(hh_sub)} households (cache: members_2023.pkl)...")
    imp_23, exp_23 = D.household_hourly(
        hh_sub, C.TRAIN_START, C.TRAIN_END, raw_dir=C.RAW_EKZ, cache=C.PROCESSED / "members_2023.pkl"
    )
    print(f"Loading 2024 hourly data for {len(hh_sub)} households (cache: households_2024.pkl)...")
    imp_24, exp_24 = D.household_hourly(
        hh_sub, C.STUDY_START, C.STUDY_END, raw_dir=C.RAW_EKZ, cache=C.PROCESSED / "households_2024.pkl"
    )

    print("Building windows...")
    X_m23, y_m23, _, _ = make_windows(imp_23, exp_23, members)
    imp_pad = pd.concat([imp_23.iloc[-LOOKBACK_HOURS:].reindex(columns=imp_24.columns), imp_24])
    exp_pad = pd.concat([exp_23.iloc[-LOOKBACK_HOURS:].reindex(columns=exp_24.columns), exp_24])

    X_m24, y_m24, _, d_m24 = make_windows(imp_pad, exp_pad, members)
    X_m24, y_m24 = _filter_by_days(X_m24, y_m24, d_m24, imp_24.index)
    X_n24, y_n24, _, d_n24 = make_windows(imp_pad, exp_pad, nonmembers)
    X_n24, y_n24 = _filter_by_days(X_n24, y_n24, d_n24, imp_24.index)

    eps_val = None if args.eps == "inf" else float(args.eps)
    print(
        f"Training MLP ({INPUT_DIM}->{HIDDEN_DIM}->{HIDDEN_DIM}->{OUTPUT_DIM}) "
        f"on {len(X_m23)} member 2023 windows | eps={args.eps}, epochs={args.epochs}..."
    )
    model, train_metrics = train(
        X_m23, y_m23,
        epsilon=eps_val,
        epochs=args.epochs,
        seed=args.seed,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    ckpt_path = model_path(args.eps)
    save_model(model, ckpt_path, meta={
        "eps": args.eps,
        "actual_epsilon": train_metrics["actual_epsilon"],
        "delta": C.DP_DELTA if eps_val is not None else None,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "n_train_windows": int(len(X_m23)),
    })

    eval_sets = [
        ("members_2023", X_m23, y_m23, train_metrics),
        ("members_2024", X_m24, y_m24, evaluate_windows(model, X_m24, y_m24)),
        ("nonmembers_2024", X_n24, y_n24, evaluate_windows(model, X_n24, y_n24)),
    ]
    rows = []
    for split_name, _, _, m in eval_sets:
        rows.append({
            "eps": args.eps,
            "actual_epsilon": round(train_metrics["actual_epsilon"], 4)
            if np.isfinite(train_metrics["actual_epsilon"]) else "inf",
            "split": split_name,
            "n_windows": m["n_windows"],
            "import_mae_kw": round(m["import_mae_kw"], 5),
            "export_mae_kw": round(m["export_mae_kw"], 5),
            "overall_mae_kw": round(m["overall_mae_kw"], 5),
            "naive_import_mae_kw": round(m["naive_import_mae_kw"], 5),
            "naive_export_mae_kw": round(m["naive_export_mae_kw"], 5),
            "naive_overall_mae_kw": round(m["naive_overall_mae_kw"], 5),
        })

    mae_path = C.RESULTS / "forecaster_mae.csv"
    mae_df = _upsert_mae_rows(rows, mae_path)
    pd.set_option("display.width", 160)
    print("\nForecaster MAE:")
    print(mae_df.to_string(index=False))

    fc = community_forecast(model, imp_pad, exp_pad, community, target_index=imp_24.index)
    fc_path = C.FORECAST_FILES[EPS_TO_FORECAST_KEY[args.eps]]
    fc_path.parent.mkdir(parents=True, exist_ok=True)
    fc.to_csv(fc_path, index_label="timestamp")

    n_nan = int(fc[["import_fc_kw", "export_fc_kw"]].isna().sum().sum())
    print(f"\nSaved model:    {ckpt_path}")
    print(f"Saved MAE CSV:  {mae_path}")
    print(f"Saved forecast: {fc_path} ({len(fc)} hours, {n_nan} NaNs)")


if __name__ == "__main__":
    main()
