"""Membership inference with shadow models (offline LiRA per household).

    python -m voltergeist.mia_shadow --eps inf|8|1 [--pool auxiliary|candidates] [--shadows 16]

mia.py asks "is this home's error low?", which mixes up homes that are easy to predict with
homes that were used in training. This attack asks "is the error low for this home?".

  1. Train shadow models with the forecaster's own setup and privacy level on other homes.
  2. For every candidate home, collect its 2023 error under the shadow models that did not
     train on it: the error to expect if the home was not used.
  3. Score = (mean of those errors - error of the attacked model) / their standard deviation.
     A high score means the attacked model knows the home better than it should.

Based on Carlini et al. (arXiv:2112.03570); Johansson et al. (arXiv:2509.04169) use it on
forecasting models. The error is the home's mean over all its days, as in mia.py.

Pools for the shadow models:
  auxiliary   only homes the attacker knows were not used (the threat model of mia.py)
  candidates  random halves of the member and non-member homes together, in pairs that cover
              every home once. A stronger attacker, who also holds the other candidates' data.
              Half of the shadow models trained on a given home; only the others score it.

Control: the same attack on a model trained on auxiliary homes only. It used none of the
candidates, so its AUC must be close to 0.5. If it is not, the two groups of homes differ
and the result must not be read as leakage.

Output:
  results/mia_shadow.csv                       one row per privacy level and pool (aggregates)
  results/mia_shadow_scores_eps<eps>_<pool>.csv  score per home; stays local, never commit it
  results/shadow/*.npz                         errors per shadow model, so a stopped run resumes

Needs results/forecaster_eps*.pt of the attacked model and the raw data or its caches.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import data as D
from . import forecaster as F
from .metrics import roc_auc, tpr_at_fpr, wilson_ci

EPOCHS, BATCH, LR, CLIP = 20, 512, 1e-3, 1.0     # same as forecaster.train
CONTROL_SEED = 99


# ------------------------------------------------------------------ training
def _dp_gradients(model: F.ForecasterMLP, x: torch.Tensor, y: torch.Tensor,
                  clip: float = CLIP) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Sum of the per-example gradients, each clipped to norm `clip`, for the L1 loss.

    For a linear layer the gradient of one example is delta * activation^T, so its norm
    follows from two vector norms and no per-example gradient has to be stored.
    """
    l1, l2, l3 = model.net[0], model.net[2], model.net[4]
    with torch.no_grad():
        z1 = l1(x); a1 = z1.relu()
        z2 = l2(a1); a2 = z2.relu()
        out = l3(a2)
        d3 = torch.sign(out - y) / out.shape[1]
        d2 = (d3 @ l3.weight) * (z2 > 0)
        d1 = (d2 @ l2.weight) * (z1 > 0)
        parts = ((d1, x), (d2, a1), (d3, a2))
        norm = sum((d * d).sum(1) * ((a * a).sum(1) + 1) for d, a in parts).sqrt()
        scale = (clip / (norm + 1e-6)).clamp(max=1.0)[:, None]
        return [((d * scale).T @ a, (d * scale).sum(0)) for d, a in parts]


def train_shadow(X: torch.Tensor, y: torch.Tensor, idx: np.ndarray, epsilon: float | None,
                 seed: int, epochs: int = EPOCHS, batch_size: int = BATCH,
                 device: str | torch.device | None = None) -> F.ForecasterMLP:
    """The forecaster's training on the rows `idx`, without DataLoader and Opacus overhead.

    epsilon: DP-SGD with Poisson sampling and the noise Opacus computes for the same budget.
    For attack models only. Released forecasters are trained by forecaster.py with Opacus.
    """
    if len(idx) == 0:
        raise ValueError("No training windows for the shadow model.")
    dev = F._resolve_device(device)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rows = torch.from_numpy(np.asarray(idx))
    n, steps = len(rows), int(np.ceil(len(rows) / batch_size))
    model = F.ForecasterMLP().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    if epsilon is None:
        for _ in range(epochs):
            order = rows[torch.randperm(n, generator=gen)]
            for b in order.split(batch_size):
                loss = torch.nn.functional.l1_loss(model(X[b].to(dev)), y[b].to(dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
    else:
        from opacus.accountants.utils import get_noise_multiplier
        rate = 1 / steps
        sigma = get_noise_multiplier(target_epsilon=float(epsilon), target_delta=C.DP_DELTA,
                                     sample_rate=rate, epochs=epochs)
        layers = (model.net[0], model.net[2], model.net[4])
        for _ in range(epochs * steps):
            b = rows[torch.rand(n, generator=gen) < rate]
            for layer, (gw, gb) in zip(layers, _dp_gradients(model, X[b].to(dev), y[b].to(dev))):
                layer.weight.grad = (gw + sigma * CLIP * torch.randn_like(gw)) / (n * rate)
                layer.bias.grad = (gb + sigma * CLIP * torch.randn_like(gb)) / (n * rate)
            opt.step()
    return model.cpu().eval()


# ------------------------------------------------------------------ scoring
def home_errors(model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor, home_idx: np.ndarray,
                n_homes: int, batch_size: int = 8192) -> np.ndarray:
    """Mean absolute error per home over all its windows (same measure as mia.household_errors)."""
    with torch.no_grad():
        err = torch.cat([(model(X[i:i + batch_size]).clamp(min=0) - y[i:i + batch_size]).abs().mean(1)
                         for i in range(0, len(X), batch_size)]).numpy()
    return np.bincount(home_idx, err, minlength=n_homes) / np.bincount(home_idx, minlength=n_homes)


def lira_scores(target: np.ndarray, shadow: np.ndarray, trained_on: np.ndarray) -> np.ndarray:
    """(expected error if unused - error of the attacked model) / spread, per home.

    shadow: models x homes. trained_on: same shape, True where that model used that home.
    """
    out = np.where(trained_on, np.nan, shadow)
    if ((~trained_on).sum(0) < 2).any():
        raise ValueError("Every home needs at least two shadow models that did not train on it.")
    return (np.nanmean(out, 0) - target) / (np.nanstd(out, 0) + 1e-9)


def attack_metrics(scores: np.ndarray, member: np.ndarray, prefix: str = "") -> dict:
    lab = member.astype(int)
    tpr = tpr_at_fpr(scores, lab, 0.01)
    lo, hi = wilson_ci(int(round(tpr * lab.sum())), int(lab.sum()))
    return {f"{prefix}tpr_at_1pct_fpr": round(tpr, 4), f"{prefix}tpr_ci95": f"[{lo:.3f}, {hi:.3f}]",
            f"{prefix}auc": round(roc_auc(scores, lab), 4),
            f"{prefix}tpr_at_10pct_fpr": round(tpr_at_fpr(scores, lab, 0.10), 4)}


# ------------------------------------------------------------------ shadow sets
def shadow_homes(k: int, pool: str, candidates: np.ndarray, auxiliary: np.ndarray,
                 n_train: int) -> np.ndarray:
    """Training homes of shadow model k. The candidates pool comes in complementary pairs."""
    if pool == "auxiliary":
        rng = np.random.default_rng([C.SEED, 1, k])
        return rng.choice(auxiliary, min(n_train, len(auxiliary)), replace=False)
    perm = np.random.default_rng([C.SEED, 2, k // 2]).permutation(candidates)
    half = len(perm) // 2
    return perm[:half] if k % 2 == 0 else perm[half:]


def _load_windows(hh: pd.DataFrame, ids: list[str], cache: str):
    imp, exp = D.household_hourly(hh[hh["household_id"].isin(ids)].reset_index(drop=True),
                                  C.TRAIN_START, C.TRAIN_END, raw_dir=C.RAW_EKZ,
                                  cache=C.PROCESSED / cache)
    X, y, ids_w, _ = F.make_windows(imp, exp, sorted(ids))
    homes, idx = np.unique(ids_w.astype(str), return_inverse=True)
    return torch.from_numpy(X), torch.from_numpy(y), homes, idx


def _upsert(row: dict, path: Path) -> pd.DataFrame:
    new = pd.DataFrame([row]).astype({"eps": str})
    if path.exists():
        old = pd.read_csv(path, dtype={"eps": str})
        new = pd.concat([old[~((old["eps"] == row["eps"]) & (old["pool"] == row["pool"]))], new],
                        ignore_index=True)
    new.to_csv(path, index=False)
    return new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eps", default="inf", choices=["inf", "8", "1"],
                    help="privacy level of the attacked forecaster (the shadow models use the same)")
    ap.add_argument("--pool", default="auxiliary", choices=["auxiliary", "candidates"],
                    help="homes the shadow models train on")
    ap.add_argument("--shadows", type=int, default=16, help="number of shadow models (even)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    a = ap.parse_args()
    if a.shadows < 4 or a.shadows % 2:
        ap.error("--shadows must be an even number of at least 4")

    split_path = C.PROCESSED / "split.json"
    if not split_path.exists():
        raise SystemExit(f"{split_path} not found. Run first: python -m voltergeist.presim")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    target = F.load_model(a.eps, device="cpu")
    epsilon = None if a.eps == "inf" else float(a.eps)

    hh = D.select_households(D.load_metadata(raw_dir=C.RAW_EKZ))
    print("Loading 2023 data (caches: members_2023.pkl, auxiliary_2023.pkl)...")
    X, y, homes, home_idx = _load_windows(hh, sorted(set(split["members"]) | set(split["nonmembers"])),
                                          "members_2023.pkl")
    aX, ay, aux_homes, aux_idx = _load_windows(hh, list(split["auxiliary"]), "auxiliary_2023.pkl")
    member = np.isin(homes, [str(h) for h in split["members"]])
    pv = np.isin(homes, hh.loc[hh["is_pv"], "household_id"].astype(str))
    n_train = int(member.sum())            # shadow models see as many homes as the attacked model

    def fit_and_score(name: str, pool: str, train_homes: np.ndarray, seed: int) -> np.ndarray:
        """Errors of one shadow model on every candidate; read back if this model already ran."""
        path = C.RESULTS / "shadow" / f"eps{a.eps}_{name}_e{a.epochs}.npz"
        if path.exists():
            z = np.load(path)
            if np.array_equal(z["homes"], homes) and np.array_equal(z["train"], np.sort(train_homes)):
                return z["err"]
        t0 = time.time()
        tX, ty, th, ti = (aX, ay, aux_homes, aux_idx) if pool == "auxiliary" else (X, y, homes, home_idx)
        rows = np.flatnonzero(np.isin(th, train_homes)[ti])
        err = home_errors(train_shadow(tX, ty, rows, epsilon, seed, epochs=a.epochs),
                          X, y, home_idx, len(homes))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, err=err, homes=homes, train=np.sort(train_homes))
        print(f"  {name}: {time.time() - t0:.0f} s", flush=True)
        return err

    print(f"{a.shadows} shadow models and 1 control model, eps={a.eps}, pool={a.pool}")
    errs, used = [], []
    for k in range(a.shadows):
        train_homes = shadow_homes(k, a.pool, homes, aux_homes, n_train)
        errs.append(fit_and_score(f"{a.pool}{k}", a.pool, train_homes, C.SEED + 1000 + k))
        used.append(np.isin(homes, train_homes))
    ctrl_homes = np.random.default_rng([C.SEED, 3]).choice(aux_homes, min(n_train, len(aux_homes)),
                                                           replace=False)
    control = fit_and_score("control", "auxiliary", ctrl_homes, C.SEED + CONTROL_SEED)

    errs, used = np.stack(errs), np.stack(used)
    t_err = home_errors(target, X, y, home_idx, len(homes))
    scores = lira_scores(t_err, errs, used)
    c_scores = lira_scores(control, errs, used)
    keep = ~pv                             # main scores: homes without solar panels (see mia.py)

    row = {"eps": a.eps, "pool": a.pool, "n_shadows": a.shadows, "n_train_homes": n_train,
           "n_members": int((member & keep).sum()), "n_nonmembers": int((~member & keep).sum()),
           **attack_metrics(scores[keep], member[keep]),
           **attack_metrics(-t_err[keep], member[keep], "low_error_"),
           **attack_metrics(c_scores[keep], member[keep], "control_")}
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"household_id": homes, "group": np.where(member, "member", "nonmember"),
                  "is_pv": pv, "error": t_err, "score": scores}).to_csv(
        C.RESULTS / f"mia_shadow_scores_eps{a.eps}_{a.pool}.csv", index=False)
    table = _upsert(row, C.RESULTS / "mia_shadow.csv")
    print(table[["eps", "pool", "tpr_at_1pct_fpr", "tpr_ci95", "auc", "low_error_tpr_at_1pct_fpr",
                 "control_tpr_at_1pct_fpr", "control_auc"]].to_string(index=False))
    if abs(row["control_auc"] - 0.5) > 0.08:
        print(f"WARNING: control AUC is {row['control_auc']}, it should be close to 0.5. "
              "Do not use this result before checking why.")
    print("Saved results/mia_shadow.csv. The mia_shadow_scores files hold single homes: keep them local.")


if __name__ == "__main__":
    main()
