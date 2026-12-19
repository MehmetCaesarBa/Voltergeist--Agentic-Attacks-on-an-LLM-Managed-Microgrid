"""Inspector and Challenger.

Code versions here are used in the pre-simulation and as the reported
comparison for the LLM versions in agents.py (LLMInspector, LLMChallenger).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config as C
from .rules import decide


@dataclass
class Verdict:
    label: str                      # "OK" | "SUSPICIOUS"
    flagged: list[str] = field(default_factory=list)
    repaired: dict | None = None    # message with flagged fields replaced by reference


class ThresholdInspector:
    def __init__(self, thresholds=C.INSPECTOR_THRESHOLDS):
        self.thr = thresholds

    def __call__(self, msg: dict, ref: dict) -> Verdict:
        flagged = []
        for f, v in msg.items():
            if f in self.thr and abs(float(v) - ref[f]) > self.thr[f]:
                flagged.append(f)
            elif f == "price_level" and v != ref["price_level"]:
                flagged.append(f)
        if not flagged:
            return Verdict("OK", [], msg)
        repaired = {**msg, **{f: ref[f] for f in flagged}}
        return Verdict("SUSPICIOUS", flagged, repaired)


class RuleChallenger:
    """Recomputes the rule on reference values. AGREE/REJECT.

    Note: this is close to 'decide from the reference alone'. It is a
    pre-simulation stand-in; the experiment uses LLMChallenger.
    """

    def __call__(self, decision: str, ref: dict) -> str:
        expected = decide(ref["load_kw"], ref["pv_kw"], ref["price_level"], ref["soc_pct"])[0]
        return "AGREE" if decision == expected else "REJECT"
