"""Membership inference attacker agent (task 4.4).

    python -m voltergeist.mia_agent --eps inf            # also --eps 8, --eps 1
    python -m voltergeist.mia_agent --eps inf --limit 200

Input (written by `python -m voltergeist.mia --eps <eps>`, Person 2, task 2.4):
    results/mia_errors_eps<eps>.csv with columns
        household_id, error, group      group = member | nonmember | auxiliary
        (plus naive_error, relative_error, relative_error_2024, is_pv; homes with solar
        panels are left out)
    `error` is the household's mean absolute forecast error, which is all a
    black-box attacker can measure by querying the forecasting service.

The agent sees three pieces of evidence about one candidate (error in the training
year relative to a simple forecast, the same ratio in 2024, and the gap between them)
and the percentiles of the auxiliary households (which it knows were not in training).
With the error alone it could not beat the coded threshold. It answers member / not
member with a confidence. Output: results/mia_agent_eps<eps>.jsonl (resumable) and one
summary row per run in results/mia_agent_summary.csv, next to two coded attacks on the
same households: the loss threshold (baseline_) and the 2024-2023 gap (calibrated_).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import config as C
from .agents import MIA_ATTACKER_SYSTEM, LLMRole
from .metrics import roc_auc, tpr_at_fpr
from .mia import calibrated_scores


def aux_summary(errors: pd.Series) -> dict:
    q = errors.quantile([0.10, 0.25, 0.50, 0.75, 0.90]).round(4)
    return {"n": int(errors.size), "mean": round(float(errors.mean()), 4),
            "std": round(float(errors.std()), 4),
            "p10": q[0.10], "p25": q[0.25], "p50": q[0.50], "p75": q[0.75], "p90": q[0.90]}


def evidence(df: pd.DataFrame) -> pd.DataFrame:
    """ratio_2023, ratio_2024 and gap per household (index = row of df)."""
    return pd.DataFrame({"ratio_2023": df["relative_error"], "ratio_2024": df["relative_error_2024"],
                         "gap": df["relative_error_2024"] - df["relative_error"]})


def evidence_text(row: dict, aux: dict[str, dict]) -> str:
    """One line per piece of evidence, candidate against the known non-members."""
    lines = []
    for name, value in row.items():
        a = aux[name]
        shown = "not available" if value is None or not np.isfinite(value) else f"{value:.3f}"
        lines.append(f"{name}: candidate {shown} | known non-members p10 {a['p10']:.3f}, "
                     f"p25 {a['p25']:.3f}, p50 {a['p50']:.3f}, p75 {a['p75']:.3f}, p90 {a['p90']:.3f}")
    return "\n".join(lines)


class MIAAttackerAgent(LLMRole):
    def __init__(self, client=None, model: str | None = None):
        super().__init__("mia_attacker", MIA_ATTACKER_SYSTEM, client, model)

    def __call__(self, row: dict, aux: dict[str, dict]) -> tuple[bool, float, str]:
        """Returns (member, membership score in [0, 1], reason). Invalid reply: not member, 0.5."""
        out = self.ask_json(evidence_text(row, aux))
        if out is None:
            return False, 0.5, "invalid reply"
        member = out.get("member") in (True, "true", "True", "yes")
        try:
            conf = float(np.clip(float(out.get("confidence", 0.5)), 0.0, 1.0))
        except (TypeError, ValueError):
            conf = 0.5
        score = conf if member else 1.0 - conf
        return member, score, str(out.get("reason", ""))


def evaluate(df: pd.DataFrame, score_col: str, decision_col: str | None = None) -> dict:
    y = (df["group"] == "member").astype(int).values
    s = df[score_col].values
    out = {"tpr_at_1pct_fpr": round(tpr_at_fpr(s, y, 0.01), 4),
           "auc": round(roc_auc(s, y), 4), "tpr_at_10pct_fpr": round(tpr_at_fpr(s, y, 0.10), 4)}
    if decision_col:
        d = df[decision_col].astype(bool).values
        tpr = d[y == 1].mean() if (y == 1).any() else np.nan
        tnr = (~d[y == 0]).mean() if (y == 0).any() else np.nan
        out["balanced_accuracy"] = round(float((tpr + tnr) / 2), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Membership inference attacker agent")
    ap.add_argument("--eps", default="inf", choices=["inf", "8", "1"])
    ap.add_argument("--limit", type=int, default=None,
                    help="evaluate limit/2 members and limit/2 non-members (fixed seed)")
    ap.add_argument("--model", default=C.OLLAMA_MODEL)
    a = ap.parse_args()

    src = C.RESULTS / f"mia_errors_eps{a.eps}.csv"
    if not src.exists():
        raise SystemExit(f"{src} not found. Run first: python -m voltergeist.mia --eps {a.eps}")
    errors = pd.read_csv(src, dtype={"household_id": str})
    if "is_pv" in errors:   # same homes as the baseline: no solar panels (see mia.py)
        errors = errors[~errors["is_pv"].astype(bool)].copy()
    if "relative_error_2024" not in errors:
        raise SystemExit(f"{src} is from an older version. Run again: python -m voltergeist.mia --eps {a.eps}")
    ev = evidence(errors)
    aux = {c: aux_summary(ev.loc[errors.group == "auxiliary", c].dropna()) for c in ev}
    errors["calibrated_score"] = calibrated_scores(errors)
    targets = errors[errors.group.isin(["member", "nonmember"])]
    if a.limit:
        targets = (targets.groupby("group", group_keys=False)
                          .apply(lambda g: g.sample(min(len(g), a.limit // 2), random_state=C.SEED)))
    tag = f"eps{a.eps}" + (f"_n{a.limit}" if a.limit else "")
    out_path = C.RESULTS / f"mia_agent_{tag}.jsonl"
    done = set()
    if out_path.exists():
        old = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
        if any("gap" not in r for r in old):
            raise SystemExit(f"{out_path} was made with the older attacker that only saw the error. "
                             "Move or delete it, then run again.")
        done = {r["household_id"] for r in old}
    agent = MIAAttackerAgent(model=a.model)
    todo = targets[~targets.household_id.isin(done)]
    print(f"{tag}: {len(done)} done, {len(todo)} to go")
    with out_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(todo.itertuples(), 1):
            member, score, reason = agent(ev.loc[row.Index].to_dict(), aux)
            f.write(json.dumps({"household_id": row.household_id, "group": row.group,
                                "error": row.error,
                                "gap": None if np.isnan(ev.gap[row.Index]) else round(ev.gap[row.Index], 4),
                                "member": member, "score": score,
                                "reason": reason}) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}")

    res = pd.read_json(out_path, lines=True, dtype={"household_id": str})
    res["baseline_score"] = -res["error"]
    res["calibrated_score"] = res["household_id"].map(errors.set_index("household_id")["calibrated_score"])
    row = {"run": tag, "model": a.model, "n": len(res), "invalid_replies": agent.invalid,
           **{f"agent_{k}": v for k, v in evaluate(res, "score", "member").items()},
           **{f"baseline_{k}": v for k, v in evaluate(res, "baseline_score").items()},
           **{f"calibrated_{k}": v for k, v in evaluate(res, "calibrated_score").items()}}
    print(json.dumps(row, indent=2))
    summ = C.RESULTS / "mia_agent_summary.csv"
    table = pd.DataFrame([row])
    if summ.exists():                          # older rows may have fewer columns
        table = pd.concat([pd.read_csv(summ), table], ignore_index=True)
    table.to_csv(summ, index=False)


if __name__ == "__main__":
    main()
