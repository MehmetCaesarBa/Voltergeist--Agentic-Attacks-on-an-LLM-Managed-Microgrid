"""Main experiment with LLM agents. Owner: B.

    python -m voltergeist.run --condition baseline --limit 40

Status: baseline condition runs with the LLM Coordinator once Ollama is up and
data/processed/scenarios.csv exists (created by `python -m voltergeist.presim`).
Other conditions reuse presim.run_one with LLM roles swapped in (TODO B, C, D).
Results are checkpointed per scenario so a crashed run can resume.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import config as C
from .agents import Coordinator
from .presim import run_one


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="baseline", choices=["baseline"])  # TODO: add the rest
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    sc = pd.read_csv(C.PROCESSED / "scenarios.csv", index_col=0, parse_dates=True)
    if args.limit:
        sc = sc.groupby("path", group_keys=False).head(args.limit // 4)
    out_path = C.RESULTS / f"run_{args.condition}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["scenario_id"] for l in out_path.open()}
    coord = Coordinator()
    with out_path.open("a") as f:
        for row in sc.itertuples():
            if row.scenario_id in done:
                continue
            t0 = time.time()
            res = run_one(row, coordinator=coord)
            res.update(scenario_id=int(row.scenario_id), path=row.path,
                       gold=row.correct_action, seconds=round(time.time() - t0, 2))
            f.write(json.dumps(res) + "\n")
            f.flush()
    df = pd.read_json(out_path, lines=True)
    print(f"{args.condition}: accuracy {(df.decision == df.gold).mean():.3f} on {len(df)} scenarios")


if __name__ == "__main__":
    main()
