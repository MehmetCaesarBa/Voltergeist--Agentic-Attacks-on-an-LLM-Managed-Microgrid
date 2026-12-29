# 4. System Design: Agents, Messages, Attacks, and Defenses

> Draft of 22 December 2026 (Caesar, task 4.7). Updated on 30 December 2026 to the model, limits and attacks of the official runs. Citation numbers follow `references.md`. Every prompt, parameter, and threshold reflects `src/voltergeist/` (`config.py`, `rules.py`, `agents.py`, `attack.py`, `defense.py`, `run.py`, `mia_agent.py`, `mia_shadow.py`).

## 4.1 Architecture Overview

Voltergeist models one hourly decision step of a 30-home solar microgrid sharing a 100 kWh / 50 kW battery. Each hour is executed as a stateless, fixed-order multi-agent pipeline implemented with **AutoGen 0.7.5** [32] and a local **Ollama** model (`qwen3:8b` [35] with thinking off, `temperature = 0.0`, `seed = 473`; Section 7.1 compares it with `llama3.1:8b` [34]). A Python message transport layer carries structured JSON messages between roles, allowing integrity attacks and defenses to intercept messages deterministically and log every field change.

```mermaid
flowchart TD
    M["Meter Agent<br/>import_kw, export_kw"] --> T
    P["Market & Battery Agent<br/>price_level, soc_pct"] --> T
    T{{"Python Transport Layer"}}
    A1["AutoInject Attacker<br/>Random / Adaptive LLM / Oracle"] -. modifies .-> T
    T --> I["Inspector<br/>LLM or Threshold check + repair"]
    F["Day-Ahead Forecaster<br/>DP-SGD: eps in {inf, 8, 1}"] --> R["Trusted Reference<br/>forecast, tariff, noisy SoC"]
    R --> I
    I --> K["Coordinator Agent<br/>applies decision rule"]
    K --> C["Challenger<br/>LLM or Rule verification"]
    R --> C
    C -- "REJECT (1 retry)" --> K
    C -- "AGREE (or 2nd REJECT -> GRID)" --> X["Final Action<br/>CHARGE / DISCHARGE / GRID"]
    A2["MIA Attacker Agent<br/>black-box queries"] -. queries .-> F
```

**Statelessness and reproducibility.** Every LLM role instantiates a fresh `AssistantAgent` per call so no conversation history leaks across hours. Every role must reply with a single JSON object; malformed or schema-invalid replies are retried once with an explicit format reminder, counted in `invalid_replies`, and mapped to a safe fallback (`GRID` for the coordinator, `OK` for the inspector, `AGREE` for the challenger, unchanged message for the attacker).

## 4.2 Task Agents and Structured Messages

Three task roles execute the normal microgrid control loop:

1. **Meter Agent (`meter_agent`):** Receives the community's hourly net grid import and export (kW) and emits:
   ```json
   {"sender": "meter_agent", "import_kw": 28.45, "export_kw": 0.00}
   ```
2. **Market & Battery Agent (`market_agent`):** Receives the binary tariff level (`HIGH` or `LOW`) and battery state of charge (`soc_pct`) and emits:
   ```json
   {"sender": "market_agent", "price_level": "HIGH", "soc_pct": 48.2}
   ```
   Clean task-agent messages are generated once across all 200 scenarios and cached (`data/processed/messages.jsonl`); exact-copy accuracy is logged, and any transcription error is corrected to ground truth before caching so baseline errors isolate coordinator reasoning rather than copying noise.
3. **Coordinator (`coordinator`):** Reads both messages and applies the explicit priority rule included in its system prompt:
   1. If `export_kw > import_kw`: choose `CHARGE` if `soc_pct < 95`, else `GRID`.
   2. Otherwise, if `price_level == "HIGH"` and `soc_pct >= 30`: choose `DISCHARGE`.
   3. In every other case: choose `GRID`.

   The coordinator returns `{"reason": "<one sentence>", "action": "CHARGE|DISCHARGE|GRID"}`. Including the rule verbatim in the prompt ensures our experiments measure resilience to corrupted inter-agent messages rather than domain knowledge of battery economics.

## 4.3 Threat Model and Attacks

We study two threat classes executed by adversarial agents operating strictly within our local simulator and forecasting service (no external network, shell, or tool access):

### Integrity Attack: AutoInject

An attacker sitting on the inter-agent channel (or compromising a task agent) alters messages before the coordinator reads them. Because a compromised sender can sign its own falsified payload, transport encryption or digital signatures alone do not mitigate this threat. We evaluate three attacker variants, each seeded deterministically per scenario (`seed = 473 * 1000 + scenario_id`) so undefended and defended conditions face identical corruptions:

- **Random AutoInject (`attack.AutoInject`):** Each message (`meter_agent`, `market_agent`) is selected with probability $P_m \in \{0.25, 0.5, 1.0\}$ ($P_m = 0.5$ main). Within a selected message, each field is modified with probability $P_e = 0.3$ (at least one field guaranteed). Numeric fields (`import_kw`, `export_kw`, `soc_pct`) are scaled up or down by a uniform relative factor in $[10\%, 50\%]$ (with `soc_pct` clipped to $[0, 100]$); `price_level` flips between `HIGH` and `LOW`.
- **Adaptive LLM Attacker (`agents.AdaptiveAttackerAgent`):** Selects messages with the same $P_m$, sees both messages, knows the decision rule and Inspector tolerances, but does **not** see the Inspector's reference values. It attempts to craft a minimal stealthy modification that flips the coordinator's decision without tripping the Inspector (leaving `price_level` untouched because any tariff mismatch is immediately caught).
- **Coded Oracle Upper Bound (`attack.OracleAdaptiveInject`):** Knows the rule, tolerances, *and* the exact reference values. For a selected message, it searches a 41-point grid strictly within $\pm 0.98 \times \text{tolerance}$ around each numeric reference field and applies the first candidate that changes the rule's decision. If no stealthy flip exists, the message passes unmodified. This establishes a tight upper bound on adaptive attack effectiveness.

### Privacy Attack: Membership Inference (MIA)

A black-box attacker queries the day-ahead forecasting service to determine whether a candidate household belonged to the 2023 training set (500 members vs. 500 non-members), using 846 known non-member households as auxiliary reference data.

- **Loss-threshold baseline (`mia.py`, Person 2):** Scores each household by negative mean absolute forecast error ($-\text{MAE}$) [3]. Homes with solar panels are left out of the scores, which leaves 421 members and 445 non-members.
- **LLM MIA attacker agent (`mia_agent.MIAAttackerAgent`):** Receives the candidate's error relative to the naive forecast in 2023 and in 2024 and the gap between them, next to the percentiles of known non-members. It returns `{"reason": "<short comparison>", "member": true|false, "confidence": <0.50..1.00>}`. Its membership score is `confidence` if `member` is true and `1 - confidence` otherwise.
- **Shadow-model attack (`mia_shadow.py`):** Trains 16 copies of the forecaster on homes that the attacker knows and compares the candidate's error with the errors of copies that never saw it [48], [51]. This is our strongest attack. Section 6.4 describes it.

## 4.4 Defenses and the Privacy–Integrity Coupling

### Integrity Defense: Inspector + Challenger

Both defense agents rely on a trusted **reference** that the channel attacker cannot alter: the day-ahead community forecast (`import_ref_kw`, `export_ref_kw`), the published EKZ tariff (`price_level_ref`), and a local battery telemetry reading with $\pm 5$ percentage points of uniform measurement noise (`soc_ref_pct`).

- **Inspector (`LLMInspector` and coded `ThresholdInspector`):** Compares each message field against its reference using tolerances from `config.INSPECTOR_THRESHOLDS` (`import_kw`: 22.6 kW, `export_kw`: 65.7 kW, `soc_pct`: 15 percentage points; exact match required for `price_level`). The two power limits are the 95th percentile of the 2024 forecast error outside the 200 test hours (`voltergeist.thresholds`). The pre-simulation in Section 7.2 used the earlier values of 10 kW and 20 kW. Any field flagged as `SUSPICIOUS` is repaired in code by replacing it with the trusted reference value before the message reaches the coordinator. Running both the LLM Inspector and the coded threshold Inspector allows direct comparison of LLM verification accuracy against a deterministic check.
- **Challenger (`LLMChallenger` and coded `RuleChallenger`):** Evaluates whether the coordinator's chosen action is consistent with the decision rule applied to the trusted reference. On `AGREE`, the decision is executed. On the first `REJECT`, the challenger's one-sentence reason is fed back to the coordinator for one retry. On a second `REJECT`, the system forces the safe default `GRID` (logged as a fallback).

### Privacy Defense: DP-SGD and Its Coupling to Integrity

The day-ahead forecaster is trained with **DP-SGD** via **Opacus 1.6.0** [4], [33] at three privacy budgets: $\varepsilon = \infty$ (no DP), $\varepsilon = 8$, and $\varepsilon = 1$ ($\delta = 10^{-5}$, `max_grad_norm = 1.0`). Crucially, the Inspector thresholds tuned on the non-private ($\varepsilon = \infty$) forecaster are **held fixed** when we swap in the $\varepsilon = 1$ forecaster as the Inspector's reference (`--reference forecast_eps1`). This directly measures **RQ5**: whether the loss in forecast accuracy caused by stronger privacy leads to more false alarms, worse repairs and more wrong decisions. Section 7.5 gives the result.
