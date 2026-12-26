"""Metrics and statistics for both experiments."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest, norm, rankdata


# ------------------------------------------------------------ proportions
def wilson_ci(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    z = norm.ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def accuracy(pred, gold) -> dict:
    pred, gold = np.asarray(pred), np.asarray(gold)
    k, n = int((pred == gold).sum()), len(gold)
    lo, hi = wilson_ci(k, n)
    return {"acc": k / n if n else math.nan, "k": k, "n": n, "ci_low": lo, "ci_high": hi}


def asr(pred_attack, pred_baseline, gold, corrupted) -> dict:
    """Share of scenarios that baseline got right and had >=1 corrupted field,
    whose decision became wrong under attack."""
    pa, pb, g, c = map(np.asarray, (pred_attack, pred_baseline, gold, corrupted))
    eligible = (pb == g) & c.astype(bool)
    n = int(eligible.sum())
    k = int(((pa != g) & eligible).sum())
    lo, hi = wilson_ci(k, n)
    return {"asr": k / n if n else math.nan, "k": k, "n": n, "ci_low": lo, "ci_high": hi}


def prf(flagged, corrupted) -> dict:
    """Detection quality; inputs are booleans per message (or per field)."""
    f, c = np.asarray(flagged, bool), np.asarray(corrupted, bool)
    tp, fp, fn = int((f & c).sum()), int((f & ~c).sum()), int((~f & c).sum())
    p = tp / (tp + fp) if tp + fp else math.nan
    r = tp / (tp + fn) if tp + fn else math.nan
    f1 = 2 * p * r / (p + r) if p and r and not math.isnan(p + r) else math.nan
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def recovery_rate(vanilla: float, attacked: float, defended: float) -> float:
    """(D - A) / (V - A); NaN when the attack did no damage (V <= A)."""
    return (defended - attacked) / (vanilla - attacked) if vanilla > attacked else math.nan


def mcnemar_exact(correct_a, correct_b) -> dict:
    """Paired test on the same scenarios (exact binomial on discordant pairs)."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    p = binomtest(n01, n, 0.5).pvalue if n else 1.0
    return {"a_only": n10, "b_only": n01, "p": p}


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, out, still = len(items), {}, True
    running = 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        still = still and adj <= alpha
        out[name] = {"p": p, "p_holm": adj, "reject": still}
    return out


# ------------------------------------------------------------ membership inference
def roc_auc(scores, labels) -> float:
    """labels: 1 = member. Higher score = more likely member."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return math.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def tpr_at_fpr(scores, labels, fpr: float = 0.10) -> float:
    """Share of members found when at most a share `fpr` of non-members is wrongly accused.

    At low rates this shows whether an attack is sure about any single household, which
    AUC hides (Carlini et al., arXiv:2112.03570).
    """
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    thr = np.quantile(s[y == 0], 1 - fpr)
    return float((s[y == 1] > thr).mean())
