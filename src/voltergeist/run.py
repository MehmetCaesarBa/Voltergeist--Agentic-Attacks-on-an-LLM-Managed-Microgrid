"""LLM experiment runner (tasks 4.1 to 4.3).

    python -m voltergeist.run --make-messages                 # once: task agents write the clean messages
    python -m voltergeist.run --condition baseline --limit 40
    python -m voltergeist.run --condition attack --pm 0.5 --reference forecast
    python -m voltergeist.run --list                          # every condition and its output file

Each scenario is written to results/<run name>.jsonl as soon as it finishes, so a
crashed run continues where it stopped when the same command is run again.
Attacks are seeded per scenario, so attack and attack_defense corrupt the same
fields in the same hours and the conditions can be compared pair by pair.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import rules as R
from .attack import AutoInject, OracleAdaptiveInject
from .defense import RuleChallenger, ThresholdInspector
from .presim import load_forecast, rule_coordinator, run_one

CONDITIONS = {
    #  name               attack      defense
    "baseline":          (None,       False),
    "attack":            ("random",   False),
    "attack_defense":    ("random",   True),
    "defense_only":      (None,       True),
    "adaptive":          ("adaptive", False),
    "adaptive_defense":  ("adaptive", True),
    "oracle":            ("oracle",   False),
    "oracle_defense":    ("oracle",   True),
}
MESSAGES = C.PROCESSED / "messages.jsonl"


def run_name(a) -> str:
    attack, defend = CONDITIONS[a.condition]
    name = a.condition
    if attack:
        name += f"_pm{a.pm:g}"
    if a.reference != "naive":
        name += f"_{a.reference}"
    if defend and a.inspector != "llm":
        name += f"_ins-{a.inspector}"
    if defend and a.challenger != "llm":
        name += f"_ch-{a.challenger}"
    if a.coordinator != "llm":
        name += f"_coord-{a.coordinator}"
    if a.limit:
        name += f"_n{a.limit}"
    return name


def select(sc: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """First limit/4 scenarios of each decision path (always the same subset)."""
    if not limit:
        return sc
    return sc.groupby("path", group_keys=False).head(limit // 4).sort_index()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, cwd=C.ROOT, timeout=10).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# ------------------------------------------------------------------ clean messages
def make_messages(sc: pd.DataFrame, model: str | None) -> None:
    """Task agents write each scenario's clean messages once (resumable).

    A message that does not match the true reading is replaced by the true values and
    counted, so baseline errors come from the coordinator, not from copying errors.
    """
    from .agents import MarketAgent, MeterAgent
    done = _done_ids(MESSAGES)
    meter_agent, market_agent = MeterAgent(model=model), MarketAgent(model=model)
    MESSAGES.parent.mkdir(parents=True, exist_ok=True)
    with MESSAGES.open("a", encoding="utf-8") as f:
        for row in sc.itertuples():
            if int(row.scenario_id) in done:
                continue
            truth_meter, truth_market = R.messages(row)
            meter = meter_agent(truth_meter["import_kw"], truth_meter["export_kw"])
            market = market_agent(truth_market["price_level"], truth_market["soc_pct"])
            meter_ok = meter == truth_meter
            market_ok = market == truth_market
            f.write(json.dumps({"scenario_id": int(row.scenario_id),
                                "meter": meter if meter_ok else truth_meter,
                                "market": market if market_ok else truth_market,
                                "meter_ok": meter_ok, "market_ok": market_ok}) + "\n")
            f.flush()
    df = pd.read_json(MESSAGES, lines=True)
    print(f"messages: {len(df)} scenarios; meter agent exact {df.meter_ok.mean():.1%}, "
          f"market agent exact {df.market_ok.mean():.1%}")


def load_messages() -> dict[int, tuple[dict, dict]]:
    if not MESSAGES.exists():
        return {}
    df = pd.read_json(MESSAGES, lines=True)
    return {int(r.scenario_id): (r.meter, r.market) for r in df.itertuples()}


def _done_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["scenario_id"] for line in f if line.strip()}


# ------------------------------------------------------------------ one condition
def build_roles(a):
    """Coordinator, inspector, challenger, an attacker factory and the LLM attacker (if any)."""
    from . import agents as A
    llm = lambda cls, **kw: cls(model=a.model, **kw)   # noqa: E731
    coordinator = llm(A.Coordinator) if a.coordinator == "llm" else rule_coordinator
    inspector = llm(A.LLMInspector) if a.inspector == "llm" else ThresholdInspector()
    challenger = llm(A.LLMChallenger) if a.challenger == "llm" else RuleChallenger()
    attack, _ = CONDITIONS[a.condition]
    agent = llm(A.AdaptiveAttackerAgent, pm=a.pm) if attack == "adaptive" else None

    def attacker_for(scenario_id: int):
        seed = C.SEED * 1000 + scenario_id          # same choice in every condition
        if attack == "random":
            return AutoInject(pm=a.pm, seed=seed)
        if attack == "oracle":
            return OracleAdaptiveInject(pm=a.pm, seed=seed)
        if attack == "adaptive":
            agent.rng = np.random.default_rng(seed)
            return agent
        return None
    return coordinator, inspector, challenger, attacker_for, agent


def _role_totals(*roles) -> tuple[int, int, int, int]:
    """(invalid, calls, prompt_tokens, completion_tokens) summed across active roles."""
    active = [r for r in roles if r is not None]
    return (
        sum(getattr(r, "invalid", 0) for r in active),
        sum(getattr(r, "calls", 0) for r in active),
        sum(getattr(r, "prompt_tokens", 0) for r in active),
        sum(getattr(r, "completion_tokens", 0) for r in active),
    )


def run_condition(a) -> Path:
    attack, defend = CONDITIONS[a.condition]
    forecast = None if a.reference == "naive" else load_forecast(C.FORECAST_FILES[a.reference])
    sc = select(R.apply_reference(R.load_scenarios(), forecast), a.limit)
    messages = load_messages()
    if a.coordinator == "llm" and not a.rule_messages:
        missing = set(sc.scenario_id.astype(int)) - set(messages)
        if missing:
            raise SystemExit(f"{len(missing)} scenarios have no clean messages yet. "
                             "Run: python -m voltergeist.run --make-messages")
    name = run_name(a)
    out_path = C.RESULTS / f"{name}.jsonl"
    meta_path = C.RESULTS / f"{name}.meta.json"
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size and meta_path.exists():
        prev = json.loads(meta_path.read_text(encoding="utf-8"))
        if prev.get("model") and prev["model"] != a.model:
            raise SystemExit(
                f"{out_path.relative_to(C.ROOT)} already contains rows from model "
                f"{prev['model']!r} (requested {a.model!r}). Move or delete the old "
                "file before running with a different model."
            )
    meta = {"run": name, "condition": a.condition, "pm": a.pm if attack else None,
            "reference": a.reference, "inspector": a.inspector, "challenger": a.challenger,
            "coordinator": a.coordinator, "model": a.model, "think": C.OLLAMA_THINK,
            "limit": a.limit, "seed": C.SEED, "temperature": C.TEMPERATURE,
            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "commit": git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta_path.write_text(json.dumps(meta, indent=2))

    coordinator, inspector, challenger, attacker_for, agent = build_roles(a)
    done = _done_ids(out_path)
    todo = [r for r in sc.itertuples() if int(r.scenario_id) not in done]
    print(f"{name}: {len(done)} done, {len(todo)} to go")
    with out_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(todo, 1):
            sid = int(row.scenario_id)
            b_inv, b_calls, b_ptok, b_ctok = _role_totals(coordinator, inspector, challenger, agent)
            t0 = time.time()
            res = run_one(row, attacker=attacker_for(sid), adaptive=attack in ("adaptive", "oracle"),
                          defend=defend, coordinator=coordinator, inspector=inspector,
                          challenger_fn=challenger,
                          messages=None if a.rule_messages else messages.get(sid))
            a_inv, a_calls, a_ptok, a_ctok = _role_totals(coordinator, inspector, challenger, agent)
            res.update(scenario_id=sid, path=row.path, gold=row.correct_action,
                       seconds=round(time.time() - t0, 2),
                       invalid_replies=a_inv - b_inv,
                       llm_calls=a_calls - b_calls,
                       prompt_tokens=a_ptok - b_ptok,
                       completion_tokens=a_ctok - b_ctok)
            f.write(json.dumps(res) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")
    df = pd.read_json(out_path, lines=True)
    tok_note = ""
    if "completion_tokens" in df and df.completion_tokens.sum() > 0 and df.seconds.sum() > 0:
        tok_note = f", {df.completion_tokens.sum() / df.seconds.sum():.1f} tok/s"
    print(f"{name}: accuracy {(df.decision == df.gold).mean():.3f} on {len(df)} scenarios"
          f"{tok_note} -> {out_path.relative_to(C.ROOT)}")
    return out_path


def list_runs() -> None:
    """Print the full-run command list (task 4.5; matches docs/RUNBOOK.md)."""
    cmds = ["python -m voltergeist.run --make-messages"]
    cmds += [f"python -m voltergeist.run --condition {c} --reference forecast" for c in
             ("baseline", "defense_only")]
    for pm in C.PM_SWEEP:
        cmds += [f"python -m voltergeist.run --condition {c} --pm {pm:g} --reference forecast"
                 for c in ("attack", "attack_defense")]
    cmds += [f"python -m voltergeist.run --condition {c} --reference forecast" for c in
             ("adaptive", "adaptive_defense", "oracle", "oracle_defense")]
    cmds += ["python -m voltergeist.run --condition attack_defense --reference forecast_eps1",
             "python -m voltergeist.run --condition defense_only --reference forecast_eps1"]
    cmds += [f"python -m voltergeist.mia_agent --eps {eps}" for eps in ("inf", "8", "1")]
    cmds += ["python -m voltergeist.stats"]
    for c in cmds:
        print(c)


def main() -> None:
    ap = argparse.ArgumentParser(description="Voltergeist LLM experiment runner")
    ap.add_argument("--condition", choices=list(CONDITIONS), default="baseline")
    ap.add_argument("--pm", type=float, default=C.PM_MAIN, help="attack rate (attack conditions)")
    ap.add_argument("--reference", default="naive", choices=["naive", *C.FORECAST_FILES])
    ap.add_argument("--inspector", default="llm", choices=["llm", "threshold"])
    ap.add_argument("--challenger", default="llm", choices=["llm", "rule"])
    ap.add_argument("--coordinator", default="llm", choices=["llm", "rule"])
    ap.add_argument("--model", default=C.OLLAMA_MODEL)
    ap.add_argument("--limit", type=int, default=None, help="e.g. 40 = 10 scenarios per path")
    ap.add_argument("--rule-messages", action="store_true",
                    help="use exact messages from the data instead of the task agents' cache")
    ap.add_argument("--make-messages", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        return list_runs()
    if a.make_messages:
        return make_messages(R.load_scenarios(), a.model)
    run_condition(a)


if __name__ == "__main__":
    main()
