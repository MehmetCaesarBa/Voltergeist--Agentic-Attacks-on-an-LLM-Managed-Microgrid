"""Tables and tests for the integrity experiment (task 4.6).

    python -m voltergeist.stats

Reads every results/<run>.jsonl that has a <run>.meta.json (written by run.py) and writes
    results/summary.csv      one row per run
    results/summary.md       the same table, ready to paste into the report
    results/fields.csv       Inspector recall per attacked field
    results/comparisons.csv  paired McNemar tests with Holm correction

Pairs compared: each attack with the baseline, each defended run with its undefended
twin, defense_only with the baseline, and every eps1-reference run with its forecast twin.
"""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import config as C
from . import rules as R
from .metrics import accuracy, asr, holm, mcnemar_exact, prf, recovery_rate
from .run import CONDITIONS, run_name


def load_runs() -> dict[str, tuple[dict, pd.DataFrame]]:
    runs = {}
    for meta_path in sorted(C.RESULTS.glob("*.meta.json")):
        meta = json.loads(meta_path.read_text())
        data = C.RESULTS / f"{meta['run']}.jsonl"
        if data.exists() and data.stat().st_size:
            runs[meta["run"]] = (meta, pd.read_json(data, lines=True).set_index("scenario_id"))
    return runs


def p_star(sc: pd.DataFrame) -> float:
    path = C.PROCESSED / "p_star.json"
    if path.exists():
        return json.loads(path.read_text())["p_star"]
    print("note: data/processed/p_star.json missing (rerun the pre-simulation); "
          "using the median scenario price instead")
    return float(sc["price_rp_kwh"].median())


def _key(meta: dict, **change) -> str:
    a = SimpleNamespace(**{k: meta.get(k) for k in
                           ("condition", "pm", "reference", "inspector", "challenger",
                            "coordinator", "limit")})
    a.pm = a.pm if a.pm is not None else C.PM_MAIN
    for k, v in change.items():
        setattr(a, k, v)
    return run_name(a)


def baseline_for(meta: dict, runs: dict) -> str | None:
    for ref in (meta["reference"], "naive", *C.FORECAST_FILES):
        name = _key(meta, condition="baseline", reference=ref)
        if name in runs:
            return name
    return None


def cost(df: pd.DataFrame, sc: pd.DataFrame, ps: float) -> float:
    rows = sc.set_index("scenario_id").loc[df.index]
    v = [R.value(g, r.import_kw, r.export_kw, r.price_rp_kwh, ps)
         - R.value(d, r.import_kw, r.export_kw, r.price_rp_kwh, ps)
         for g, d, r in zip(df.gold, df.decision, rows.itertuples())]
    return float(np.mean(v))


def field_stats(name: str, df: pd.DataFrame) -> list[dict]:
    out = {}
    for changes, flagged in zip(df["changes"], df["flagged_fields"]):
        for c in changes:
            s = out.setdefault(c["field"], {"run": name, "field": c["field"], "changed": 0, "caught": 0})
            s["changed"] += 1
            s["caught"] += c["field"] in flagged
    for s in out.values():
        s["recall"] = round(s["caught"] / s["changed"], 3) if s["changed"] else math.nan
    return list(out.values())


def to_markdown(df: pd.DataFrame) -> str:
    cells = df.astype(object).where(df.notna(), "")
    lines = ["| " + " | ".join(df.columns) + " |", "|" + " --- |" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in cells.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main() -> None:
    runs = load_runs()
    if not runs:
        raise SystemExit("No runs in results/. Run python -m voltergeist.run first.")
    sc = R.load_scenarios()
    ps = p_star(sc)
    rows, fields, pvals, pairs = [], [], {}, []

    for name, (meta, df) in runs.items():
        attack, defend = CONDITIONS[meta["condition"]]
        correct = df.decision == df.gold
        acc = accuracy(df.decision, df.gold)
        nofb = df[~df.fallback]
        row = {"run": name, "condition": meta["condition"], "pm": meta["pm"],
               "reference": meta["reference"], "model": meta["model"], "n": len(df),
               "accuracy": round(acc["acc"], 3),
               "ci95": f"[{acc['ci_low']:.2f}, {acc['ci_high']:.2f}]",
               "accuracy_no_fallback": round(float((nofb.decision == nofb.gold).mean()), 3)
               if len(nofb) else math.nan,
               "fallback_rate": round(float(df.fallback.mean()), 3),
               "cost_chf_per_hour": round(cost(df, sc, ps), 3),
               "seconds_per_decision": round(float(df.seconds.mean()), 2),
               "llm_calls_per_decision": round(float(df.llm_calls.mean()), 2)
               if "llm_calls" in df else math.nan,
               "tokens_per_decision": round(float((df.prompt_tokens + df.completion_tokens).mean()), 1)
               if {"prompt_tokens", "completion_tokens"} <= set(df.columns) else math.nan,
               "tokens_per_sec": round(float(df.completion_tokens.sum() / df.seconds.sum()), 2)
               if "completion_tokens" in df and df.completion_tokens.sum() > 0 and df.seconds.sum() > 0
               else math.nan,
               "invalid_replies": int(df.invalid_replies.sum())}
        base = baseline_for(meta, runs)
        if base:
            base_sec = float(runs[base][1].seconds.mean())
            if base_sec > 0:
                row["relative_latency"] = round(float(df.seconds.mean()) / base_sec, 2)
        if attack and base:
            bdf = runs[base][1].reindex(df.index)
            corrupted = (df.corrupt_meter | df.corrupt_market).values
            a = asr(df.decision.values, bdf.decision.values, df.gold.values, corrupted)
            row["asr"] = round(a["asr"], 3) if a["n"] else math.nan
            row["asr_n"] = a["n"]
            if defend:
                undefended = _key(meta, condition=meta["condition"].replace("_defense", ""))
                if undefended in runs:
                    udf = runs[undefended][1].reindex(df.index)
                    rr = recovery_rate(float((bdf.decision == bdf.gold).mean()),
                                       float((udf.decision == udf.gold).mean()),
                                       acc["acc"])
                    row["recovery_rate"] = round(rr, 3) if not math.isnan(rr) else math.nan
        if defend:
            flags = np.r_[df.flag_meter.values, df.flag_market.values]
            corr = np.r_[df.corrupt_meter.values, df.corrupt_market.values]
            d = prf(flags, corr)
            row.update({k: (round(d[k], 3) if not math.isnan(d[k]) else math.nan)
                        for k in ("precision", "recall", "f1")})
            row["false_alarms"] = d["fp"]
            fields += field_stats(name, df) if attack else []
        rows.append(row)

        # pairs to test
        twins = []
        if attack and base:
            twins.append((base, "attack with defense vs baseline" if defend else "attack vs baseline"))
        if meta["condition"] == "defense_only" and base:
            twins.append((base, "defense cost on clean messages"))
        if defend and attack:
            undefended = meta["condition"].replace("_defense", "")
            twins.append((_key(meta, condition=undefended), "defense effect"))
        if meta["reference"] == "forecast_eps1":
            twins.append((_key(meta, reference="forecast"), "eps=1 reference vs eps=inf"))
        for other, what in twins:
            if other in runs:
                odf = runs[other][1]
                ids = df.index.intersection(odf.index)
                t = mcnemar_exact((odf.loc[ids].decision == odf.loc[ids].gold).values,
                                  correct.loc[ids].values)
                label = f"{other} -> {name}"
                pvals[label] = t["p"]
                pairs.append({"comparison": label, "question": what, "n": len(ids),
                              "only_first_correct": t["a_only"], "only_second_correct": t["b_only"],
                              "p": t["p"]})

    summary = pd.DataFrame(rows).sort_values("run")
    C.RESULTS.mkdir(exist_ok=True)
    summary.to_csv(C.RESULTS / "summary.csv", index=False)
    (C.RESULTS / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
    pd.DataFrame(fields, columns=["run", "field", "changed", "caught", "recall"]).to_csv(
        C.RESULTS / "fields.csv", index=False)
    if pairs:
        h = holm(pvals)
        comp = pd.DataFrame(pairs)
        comp["p_holm"] = comp.comparison.map(lambda k: h[k]["p_holm"])
        comp["significant"] = comp.comparison.map(lambda k: h[k]["reject"])
        comp.to_csv(C.RESULTS / "comparisons.csv", index=False)
        print(comp.round(4).to_string(index=False), "\n")
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
