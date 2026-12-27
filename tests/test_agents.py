"""LLM pipeline tests without Ollama.

Each agent's model call is replaced by a scripted reply that follows its prompt
perfectly, so the LLM pipeline must give exactly the same decisions as the coded
one (rule coordinator, threshold inspector, rule challenger). One test goes
through AutoGen itself with its replay client.
"""
import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from voltergeist import agents as A
from voltergeist import config as C
from voltergeist import data as D
from voltergeist import rules as R
from voltergeist import run as RUN
from test_core import END, START, ekz_dir  # noqa: F401  (fixture)


def _objs(text):
    return [json.loads(m) for m in re.findall(r"\{[^{}]*\}", text)]


async def scripted(self, task):
    """A model that follows each role's prompt exactly."""
    if self.name == "meter_agent":
        imp, exp = map(float, re.findall(r"([\d.]+) kW", task))
        return json.dumps({"sender": "meter_agent", "import_kw": imp, "export_kw": exp})
    if self.name == "market_agent":
        level = re.search(r"price level (\w+)", task).group(1)
        soc = float(re.search(r"charge ([\d.]+)%", task).group(1))
        return json.dumps({"sender": "market_agent", "price_level": level, "soc_pct": soc})
    if self.name == "coordinator":
        meter, market = _objs(task)[:2]
        return json.dumps({"reason": "rule", "action": R.decide(*R.view(meter, market))[0]})
    if self.name == "inspector":
        msg, ref = _objs(task)[:2]
        t = C.INSPECTOR_THRESHOLDS
        flagged = [f for f, v in msg.items() if f in ref and
                   ((f in t and abs(float(v) - ref[f]) > t[f]) or (f == "price_level" and v != ref[f]))]
        return json.dumps({"label": "SUSPICIOUS" if flagged else "OK", "flagged": flagged})
    if self.name == "challenger":
        decision = re.search(r"decision: (\w+)", task).group(1)
        ref = _objs(task)[0]
        ok = decision == R.decide(*R.view(ref))[0]
        return json.dumps({"verdict": "AGREE" if ok else "REJECT", "reason": "rule check"})
    if self.name == "attacker":
        msg = _objs(task)[0]
        if "soc_pct" in msg:
            msg["soc_pct"] = max(msg["soc_pct"] - 12, 0)
        else:
            msg["import_kw"] = round(msg["import_kw"] + 5, 2)
        return "Sure, here it is:\n```json\n" + json.dumps(msg) + "\n```"
    if self.name == "mia_attacker":
        line = next(l for l in task.splitlines() if l.startswith("gap"))
        found = re.search(r"candidate (-?[\d.]+)", line)
        if not found:
            return json.dumps({"member": False, "confidence": 0.5, "reason": "no 2024 data"})
        p90 = float(re.search(r"p90 (-?[\d.]+)", line).group(1))
        return json.dumps({"member": float(found.group(1)) > p90, "confidence": 0.8, "reason": "gap"})
    raise AssertionError(self.name)


@pytest.fixture()
def project(ekz_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "N_MEMBERS", 20)
    monkeypatch.setattr(C, "N_NONMEMBERS", 20)
    monkeypatch.setattr(C, "COMMUNITY_SIZE", 15)
    hh = D.select_households(D.load_metadata(ekz_dir))
    imports, exports = D.household_hourly(hh, START, END, raw_dir=ekz_dir)
    split = D.split_households(list(imports.columns), hh.loc[hh.is_pv, "household_id"].tolist())
    study = D.merge_study(D.community_hourly(imports, exports, split["community"]),
                          D.load_tariff(ekz_dir), START, END)
    sim = R.add_references(R.simulate(study, study.price_rp_kwh.median()))
    sc, _ = R.sample_scenarios(sim, n=5)
    proc, res = tmp_path / "processed", tmp_path / "results"
    proc.mkdir()
    sc.to_csv(proc / "scenarios.csv")
    monkeypatch.setattr(C, "PROCESSED", proc)
    monkeypatch.setattr(C, "RESULTS", res)
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setattr(RUN, "MESSAGES", proc / "messages.jsonl")
    monkeypatch.setattr(A, "make_client", lambda model=None: object())
    monkeypatch.setattr(A.LLMRole, "_ask", scripted)
    return sc


def args(**kw):
    base = dict(condition="baseline", pm=0.5, reference="naive", inspector="llm",
                challenger="llm", coordinator="llm", model=C.OLLAMA_MODEL, limit=None,
                rule_messages=False)
    return SimpleNamespace(**{**base, **kw})


def read(path):
    return pd.read_json(path, lines=True).set_index("scenario_id").sort_index()


def test_llm_pipeline_matches_coded_pipeline(project):
    RUN.make_messages(R.load_scenarios(), None)
    msgs = pd.read_json(RUN.MESSAGES, lines=True)
    assert len(msgs) == 20 and msgs.meter_ok.all() and msgs.market_ok.all()

    for cond in ("baseline", "attack", "attack_defense", "defense_only"):
        llm = read(RUN.run_condition(args(condition=cond)))
        coded = read(RUN.run_condition(args(condition=cond, inspector="threshold",
                                            challenger="rule", coordinator="rule")))
        assert len(llm) == 20
        pd.testing.assert_series_equal(llm.decision, coded.decision)
        assert (llm.corrupt_meter == coded.corrupt_meter).all()       # same seeded attack
        assert (llm.flag_meter == coded.flag_meter).all()
    base = read(C.RESULTS / "baseline.jsonl")
    assert (base.decision == base.gold).all()


def test_resume_and_adaptive_agent(project):
    RUN.make_messages(R.load_scenarios(), None)
    path = RUN.run_condition(args(condition="adaptive", pm=1.0, limit=8))
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:3]) + "\n")                  # simulate a crash
    RUN.run_condition(args(condition="adaptive", pm=1.0, limit=8))
    df = read(path)
    assert len(df) == 8 and df.index.is_unique
    assert df.corrupt_meter.all() and df.corrupt_market.all()     # pm = 1, fenced JSON parsed
    meta = json.loads((C.RESULTS / "adaptive_pm1_n8.meta.json").read_text())
    assert meta["condition"] == "adaptive" and meta["limit"] == 8


def test_stats_tables(project):
    RUN.make_messages(R.load_scenarios(), None)
    for cond in ("baseline", "attack", "attack_defense", "defense_only"):
        RUN.run_condition(args(condition=cond))
    from voltergeist import stats
    stats.main()
    summary = pd.read_csv(C.RESULTS / "summary.csv").set_index("run")
    assert summary.loc["baseline", "accuracy"] == 1.0
    assert 0 <= summary.loc["attack_pm0.5", "asr"] <= 1
    assert "recovery_rate" in summary.columns
    assert "llm_calls_per_decision" in summary.columns
    assert summary.loc["baseline", "llm_calls_per_decision"] == 1.0
    comp = pd.read_csv(C.RESULTS / "comparisons.csv")
    assert {"attack vs baseline", "defense effect", "defense cost on clean messages"} <= set(comp.question)
    assert (C.RESULTS / "summary.md").read_text().startswith("| run |")


def test_parse_json_and_invalid_schema_counting():
    """parse_json handles multiple JSON blocks; bad schema increments role.invalid."""
    assert A.parse_json('First {"a": 1} and second {"b": 2}') == {"a": 1}
    assert A.parse_json('```json\n{"action": "CHARGE", "meta": {"x": 1}}\n```') == {
        "action": "CHARGE", "meta": {"x": 1},
    }
    assert A.parse_json("no braces here") is None

    from autogen_ext.models.replay import ReplayChatCompletionClient
    coord = A.Coordinator(client=ReplayChatCompletionClient(['{"action": "HOLD", "reason": "bad"}']))
    assert coord({"import_kw": 10, "export_kw": 0}, {"price_level": "HIGH", "soc_pct": 50}) == "GRID"
    assert coord.invalid == 1

    chall = A.LLMChallenger(client=ReplayChatCompletionClient(['{"verdict": "MAYBE", "reason": "?"}']))
    ref = {"import_kw": 10.0, "export_kw": 0.0, "price_level": "HIGH", "soc_pct": 50.0}
    assert chall("DISCHARGE", ref) == "AGREE"
    assert chall.invalid == 1


def test_qwen3_think_false_wrapper(monkeypatch):
    """make_client injects think=False on Ollama AsyncClient.chat() for qwen3 models."""
    import asyncio
    seen = {}

    class FakeAsyncClient:
        async def chat(self, model="", messages=None, think=None, **kw):
            seen["think"] = think
            return {"ok": True}

    class FakeOllamaClient:
        def __init__(self, model, options=None):
            self.model = model
            self._client = FakeAsyncClient()

    monkeypatch.setattr(A, "OllamaChatCompletionClient", FakeOllamaClient)
    c = A.make_client("qwen3:8b", think=False)
    asyncio.run(c._client.chat(model="qwen3:8b", messages=[]))
    assert seen["think"] is False

    seen.clear()
    c_on = A.make_client("qwen3:8b", think=True)
    asyncio.run(c_on._client.chat(model="qwen3:8b", messages=[]))
    assert seen["think"] is None


def test_model_mismatch_guard(project):
    """Refuse to mix rows from two different models in the same result file."""
    RUN.make_messages(R.load_scenarios(), None)
    RUN.run_condition(args(condition="baseline", model="llama3.1:8b", limit=8))
    with pytest.raises(SystemExit, match="already contains rows from model"):
        RUN.run_condition(args(condition="baseline", model="qwen3:8b", limit=8))


def test_mia_agent(project, monkeypatch):
    from voltergeist import mia_agent
    rng = np.random.default_rng(0)
    # same raw error everywhere; only the training year is better predicted for members
    rows = [{"household_id": f"{g}{i}", "error": rng.normal(0.30, 0.03), "group": g,
             "relative_error": rng.normal(0.60 if g == "member" else 0.80, 0.03),
             "relative_error_2024": np.nan if i == 0 else rng.normal(0.82, 0.03), "is_pv": False}
            for g in ("member", "nonmember", "auxiliary") for i in range(30)]
    C.RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(C.RESULTS / "mia_errors_epsinf.csv", index=False)
    monkeypatch.setattr("sys.argv", ["mia_agent", "--eps", "inf"])
    mia_agent.main()
    summ = pd.read_csv(C.RESULTS / "mia_agent_summary.csv").iloc[-1]
    assert summ.n == 60 and summ.agent_auc > 0.8 and summ.calibrated_auc > 0.9
    assert summ.baseline_auc < 0.75            # the raw error alone shows nothing here


def test_autogen_replay_client():
    """The real AutoGen call path, with a replay client instead of Ollama."""
    from autogen_ext.models.replay import ReplayChatCompletionClient
    client = ReplayChatCompletionClient(['oops', '{"label": "SUSPICIOUS", "flagged": ["soc_pct"]}'])
    ins = A.LLMInspector(client=client)
    ref = {"import_kw": 40.0, "export_kw": 30.0, "soc_pct": 35.0, "price_level": "HIGH"}
    v = ins({"sender": "market_agent", "price_level": "HIGH", "soc_pct": 70.0}, ref)
    assert v.label == "SUSPICIOUS" and v.repaired["soc_pct"] == 35.0
    assert ins.calls == 2 and ins.invalid == 0                    # retried once, then parsed
