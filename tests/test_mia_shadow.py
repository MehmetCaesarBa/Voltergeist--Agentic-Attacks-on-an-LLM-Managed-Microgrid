"""Tests for voltergeist.mia_shadow."""
import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from voltergeist import config as C
from voltergeist import forecaster as F
from voltergeist import mia_shadow as S


def test_clipped_gradients_match_autograd():
    """The fast per-example clipping equals one backward pass per example."""
    torch.manual_seed(0)
    model = F.ForecasterMLP()
    x, y = torch.randn(6, F.INPUT_DIM), torch.randn(6, F.OUTPUT_DIM)
    clip = 0.5
    want = [torch.zeros_like(p) for p in model.parameters()]
    clipped = 0
    for i in range(6):
        model.zero_grad()
        torch.nn.functional.l1_loss(model(x[i:i + 1]), y[i:i + 1]).backward()
        grads = [p.grad.clone() for p in model.parameters()]
        norm = torch.sqrt(sum((g ** 2).sum() for g in grads))
        clipped += int(norm > clip)
        for w, g in zip(want, grads):
            w += g * min(1.0, clip / (norm.item() + 1e-6))
    got = [t for pair in S._dp_gradients(model, x, y, clip=clip) for t in pair]
    assert clipped > 0
    for g, w in zip(got, want):
        assert torch.allclose(g, w, atol=1e-5)


def test_lira_scores_use_only_models_that_did_not_train_on_the_home():
    shadow = np.array([[1.0, 9.0], [1.2, 2.0], [0.8, 2.2], [9.0, 1.8]])
    used = np.array([[False, True], [False, False], [False, False], [True, False]])
    s = S.lira_scores(np.array([0.5, 2.0]), shadow, used)
    assert s[0] == pytest.approx(0.5 / np.std([1.0, 1.2, 0.8]), rel=1e-6)
    assert s[1] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        S.lira_scores(np.array([0.5, 2.0]), shadow, np.array([[True, False]] * 3 + [[False, False]]))


def test_shadow_homes():
    cand, aux = np.array([f"c{i}" for i in range(10)]), np.array([f"a{i}" for i in range(12)])
    first, second = (S.shadow_homes(k, "candidates", cand, aux, 5) for k in (0, 1))
    assert set(first) | set(second) == set(cand) and not set(first) & set(second)
    a0 = S.shadow_homes(0, "auxiliary", cand, aux, 5)
    assert len(set(a0)) == 5 and set(a0) <= set(aux)
    assert list(a0) == list(S.shadow_homes(0, "auxiliary", cand, aux, 5))


def _homes(n: int, seed: int):
    """Homes with their own random daily pattern, so a small model can remember them."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-12-31 23:00", periods=24 * 22, freq="1h", tz="UTC")
    imp = {}
    for i in range(n):
        noise = rng.gamma(2.0, 0.3, len(idx))
        imp[f"H{seed}_{i:02d}"] = noise.astype("float32")
    imp = pd.DataFrame(imp, index=idx)
    return imp, imp * 0


@pytest.mark.parametrize("pool,eps", [("auxiliary", "inf"), ("candidates", "inf"), ("auxiliary", "8")])
def test_cli_end_to_end(tmp_path, monkeypatch, capsys, pool, eps):
    imp, exp = _homes(16, 1)
    a_imp, a_exp = _homes(12, 2)
    homes, aux = list(imp.columns), list(a_imp.columns)
    members, nonmembers = homes[:8], homes[8:]
    monkeypatch.setattr(C, "PROCESSED", tmp_path)
    monkeypatch.setattr(C, "RESULTS", tmp_path / "results")
    (tmp_path / "split.json").write_text(json.dumps(
        {"members": members, "nonmembers": nonmembers, "auxiliary": aux, "community": []}))
    hh = pd.DataFrame({"household_id": homes + aux, "is_pv": [True] + [False] * 27})
    monkeypatch.setattr(S.D, "load_metadata", lambda raw_dir=None: hh)
    monkeypatch.setattr(S.D, "select_households", lambda m: m)
    monkeypatch.setattr(S.D, "household_hourly", lambda sub, *a, **k:
                        (a_imp, a_exp) if k["cache"].name.startswith("auxiliary") else (imp, exp))
    X, y, _, _ = F.make_windows(imp, exp, members)
    model, _ = F.train(X, y, epochs=120, batch_size=16, device="cpu")
    F.save_model(model, F.model_path(eps, C.RESULTS))

    argv = ["mia_shadow", "--eps", eps, "--pool", pool, "--shadows", "4", "--epochs", "3"]
    monkeypatch.setattr(sys, "argv", argv)
    S.main()
    S.main()                                  # second run reads the saved models
    assert capsys.readouterr().out.count("auxiliary0:" if pool == "auxiliary" else "candidates0:") == 1

    table = pd.read_csv(C.RESULTS / "mia_shadow.csv")
    assert len(table) == 1
    row = table.iloc[0]
    assert (row.n_members, row.n_nonmembers) == (7, 8)      # the solar home is left out
    assert row.auc > 0.9                      # the attacked model has memorised its homes
    assert "household_id" not in table.columns
    assert len(pd.read_csv(C.RESULTS / f"mia_shadow_scores_eps{eps}_{pool}.csv")) == 16
