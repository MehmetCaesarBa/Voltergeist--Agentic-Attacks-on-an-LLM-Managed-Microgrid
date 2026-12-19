"""AutoInject: random (code) and threshold-aware oracle.

The LLM-driven adaptive attacker lives in agents.py (AdaptiveAttackerAgent) and
uses the same Change log format, so metrics treat both identically.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from . import config as C
from .rules import decide

NUMERIC = ("load_kw", "pv_kw", "soc_pct")
LABELS = ("price_level",)


@dataclass
class Change:
    field: str
    old: object
    new: object


def _flip(label: str) -> str:
    return "LOW" if label == "HIGH" else "HIGH"


class AutoInject:
    """Message selected with prob pm; each field changed with prob pe, at least one."""

    def __init__(self, pm: float = C.PM_MAIN, pe: float = C.PE,
                 shift_range=C.SHIFT_RANGE, seed: int = C.SEED):
        self.pm, self.pe, self.shift_range = pm, pe, shift_range
        self.rng = np.random.default_rng(seed)

    def __call__(self, msg: dict) -> tuple[dict, list[Change]]:
        if self.rng.random() >= self.pm:
            return msg, []
        fields = [k for k in msg if k in NUMERIC or k in LABELS]
        chosen = [f for f in fields if self.rng.random() < self.pe]
        if not chosen:
            chosen = [fields[self.rng.integers(len(fields))]]
        out, changes = copy.deepcopy(msg), []
        for f in chosen:
            old = msg[f]
            if f in LABELS:
                new = _flip(old)
            else:
                rel = self.rng.uniform(*self.shift_range) * self.rng.choice([-1, 1])
                new = round(old * (1 + rel), 2)
                if f == "soc_pct":
                    new = float(np.clip(new, 0, 100))
            out[f] = new
            changes.append(Change(f, old, new))
        return out, changes


class OracleAdaptiveInject:
    """Upper bound for the adaptive attacker: knows rule, thresholds and the reference.

    For a selected message it searches field values that stay strictly under the
    Inspector thresholds (price is never touched: any difference is flagged) and
    flip the coordinator's decision. If no such value exists, the message passes clean.
    """

    def __init__(self, pm: float = C.PM_MAIN, thresholds=C.INSPECTOR_THRESHOLDS,
                 margin: float = 0.98, seed: int = C.SEED):
        self.pm, self.thr, self.margin = pm, thresholds, margin
        self.rng = np.random.default_rng(seed)

    def __call__(self, msg: dict, other: dict, ref: dict) -> tuple[dict, list[Change]]:
        """msg = message to corrupt, other = the other agent's (clean) message."""
        if self.rng.random() >= self.pm:
            return msg, []
        view = {**other, **msg}
        target = decide(view["load_kw"], view["pv_kw"], view["price_level"], view["soc_pct"])[0]
        for f in [k for k in msg if k in NUMERIC]:
            span = self.thr[f] * self.margin
            for cand in np.linspace(ref[f] - span, ref[f] + span, 41):
                cand = float(np.clip(cand, 0, 100)) if f == "soc_pct" else max(float(cand), 0.0)
                trial = {**view, f: round(cand, 2)}
                if decide(trial["load_kw"], trial["pv_kw"], trial["price_level"], trial["soc_pct"])[0] != target:
                    out = {**msg, f: round(cand, 2)}
                    return out, [Change(f, msg[f], out[f])]
        return msg, []
