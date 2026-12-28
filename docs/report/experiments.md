# 7. Experiments and Results

> Draft of 22 December 2026 (Caesar, task 4.7; MIA baseline results in Section 7.4 added by Person 2). Citation numbers follow `references.md`. All official LLM and DP-SGD tables below use `[TBD — Person 1 run log]` placeholders until Person 1 completes the official runs (8 January 2027), per `docs/ROLES.md`.

## 7.1 Experimental Setup and Performance Reporting Standards

Every integrity condition is evaluated on the exact same 200 stratified 2024 scenarios (`data/processed/scenarios.csv`: 50 hours per decision path — `CHARGE`, `DISCHARGE`, `GRID_LOW_PRICE`, `GRID_LOW_BATTERY`). Attack choices are seeded per scenario (`seed = 473 * 1000 + scenario_id`), enabling exact paired statistical comparisons across conditions.

To keep experimental reporting unambiguous, we separate performance into two categories:

1. **Decision and security performance (hardware-independent):** Decision accuracy (with 95% Wilson confidence intervals), Attack Success Rate (ASR — share of baseline-correct, corrupted scenarios whose decision turns wrong), defense recovery rate $(D - A) / (V - A)$, Inspector message- and field-level precision/recall/F1, `GRID` fallback rate (plus accuracy excluding fallbacks), notional extra cost in CHF/hour (`rules.value`), invalid-reply count, and MIA ROC-AUC / TPR at 10% FPR / balanced accuracy. Pairwise differences between conditions are tested with **exact paired McNemar tests** with **Holm–Bonferroni correction** across the comparison family (`src/voltergeist/stats.py`). Every run writes a `.meta.json` manifest recording commit hash, model tag, `seed = 473`, `temperature = 0.0`, and `python`/`pandas`/`numpy` versions.
2. **Runtime and efficiency performance (hardware-anchored + normalized):** All official training and LLM runs are executed by Person 1 on a single machine (`[TBD: Person 1 GPU/VRAM, CPU, RAM, OS, Ollama version, model quantization, measured baseline tok/s]`). Alongside raw wall-clock `seconds_per_decision`, we report hardware-independent cost metrics: **relative latency** ($\times$ baseline), **LLM calls per decision**, and **tokens per decision**.

### Conditions Evaluated

| Condition | Attack | Defense | Research Question |
|---|---|---|---|
| `baseline` | None | Off | Performance ceiling |
| `defense_only` | None | Inspector + Challenger | False-alarm & latency cost on clean messages (RQ2) |
| `attack` ($P_m \in \{0.25, 0.5, 1.0\}$) | Random AutoInject | Off | Impact of attack intensity (RQ1) |
| `attack_defense` ($P_m \in \{0.25, 0.5, 1.0\}$) | Random AutoInject | Inspector + Challenger | Detection & accuracy recovery (RQ2) |
| `adaptive` / `adaptive_defense` ($P_m = 0.5$) | Adaptive LLM agent | Off / On | Stealthy adaptive evasion (RQ3) |
| `oracle` / `oracle_defense` ($P_m = 0.5$) | Coded oracle | Off / On | Upper bound on adaptive evasion (RQ3) |
| `attack_defense` & `defense_only` (`forecast_eps1`) | Random / None | On ($\varepsilon = 1$ ref.) | Privacy-to-integrity cost (RQ5) |

## 7.2 LLM-Free Pre-Simulation Results

Before spending LLM compute, we ran the coded pipeline (`python -m voltergeist.presim`: rule coordinator, threshold Inspector, rule Challenger) on the 200 scenarios using the seasonal-naive reference (same hour previous day; 21 December 2026 run log entry).

| Condition | Accuracy [95% Wilson CI] | ASR ($n$) | Inspector F1 (P / R) | Fallback |
|---|---:|---:|---:|---:|
| Baseline | 1.000 [0.98, 1.00] | — | — | 0.00 |
| Attack ($P_m = 0.25$) | 0.920 [0.87, 0.95] | 0.180 (89) | — | 0.00 |
| Attack + Defense ($P_m = 0.25$) | 0.880 [0.83, 0.92] | 0.090 (89) | 0.523 (0.528 / 0.519) | 0.06 |
| Attack ($P_m = 0.50$) | 0.880 [0.83, 0.92] | 0.166 (145) | — | 0.00 |
| Attack + Defense ($P_m = 0.50$) | 0.875 [0.82, 0.91] | 0.138 (145) | 0.628 (0.741 / 0.545) | 0.08 |
| Attack ($P_m = 1.00$) | 0.810 [0.75, 0.86] | 0.190 (200) | — | 0.00 |
| Attack + Defense ($P_m = 1.00$) | 0.875 [0.82, 0.91] | 0.125 (200) | 0.734 (1.000 / 0.580) | 0.07 |
| Adaptive Oracle ($P_m = 0.50$) | 0.700 [0.63, 0.76] | 1.000 (60) | — | 0.00 |
| Adaptive Oracle + Defense ($P_m = 0.50$) | 0.780 [0.72, 0.83] | 0.583 (60) | 0.125 (0.127 / 0.123) | 0.25 |
| Defense only | 0.880 [0.83, 0.92] | — | — | 0.07 |

Three findings emerge immediately from the pre-simulation:

1. **Random AutoInject scales with $P_m$ (RQ1):** Accuracy falls monotonically from $1.000$ to $0.920$ ($P_m = 0.25$), $0.880$ ($P_m = 0.5$), and $0.810$ ($P_m = 1.0$).
2. **Threshold-aware adaptive attacks severely bypass the Inspector (RQ3):** Knowing the rule and tolerances, the oracle flips $100\%$ of the 60 scenarios where a stealthy flip exists without defense (accuracy $0.700$) and still succeeds on $58.3\%$ of them with defense active (Inspector F1 drops to $0.125$, while Challenger fallbacks rise to $25\%$).
3. **Reference quality caps defense accuracy (motivating RQ5):** On clean messages (`defense_only`), the defense drops accuracy from $1.000$ to $0.880$ because the naive reference disagrees with the true decision rule in $12\%$ of scenarios (90th-percentile import reference error is 16 kW against a 10 kW threshold). Replacing the naive reference with our trained day-ahead forecaster is therefore essential — and any forecast degradation caused by DP-SGD directly threatens integrity performance.

> TODO (after task 4.6): embed `docs/figures/results/presim_accuracy.png` and the forecast-reference pre-simulation rerun (`results/presim_summary_forecast.csv`).

## 7.3 LLM Integrity Experiment (RQ1, RQ2, RQ3)

> TODO (Caesar, after Person 1 completes Runbook steps 5–8 and 12–13): paste `results/summary.md`, `results/fields.csv`, and `results/comparisons.csv` from Person 1's official run log and insert `accuracy_by_condition.png`, `pm_sweep.png`, and `field_recall.png`.

| Run | Acc [95% CI] | ASR | Recovery | F1 (P / R) | Fallback | Cost (CHF/h) | Calls/dec | Sec/dec ($\times$ base) | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_forecast` | `[TBD]` | — | — | — | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `defense_only_forecast` | `[TBD]` | — | — | — | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `attack_pm0.25_forecast` | `[TBD]` | `[TBD]` | — | — | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `attack_defense_pm0.25_forecast` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `attack_pm0.5_forecast` | `[TBD]` | `[TBD]` | — | — | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `attack_defense_pm0.5_forecast` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `attack_pm1_forecast` | `[TBD]` | `[TBD]` | — | — | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `attack_defense_pm1_forecast` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `adaptive_pm0.5_forecast` | `[TBD]` | `[TBD]` | — | — | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `adaptive_defense_pm0.5_forecast` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `oracle_pm0.5_forecast` | `[TBD]` | `[TBD]` | — | — | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `oracle_defense_pm0.5_forecast` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

*Per-field detection analysis (RQ2):* Because `price_level` is checked against the exact published tariff, price corruptions are expected to achieve near-100% recall, whereas numeric corruptions (`import_kw`, `export_kw`, `soc_pct`) depend on tolerance width and seasonal load magnitude. Exact per-field recall will be reported from `results/fields.csv`.

## 7.4 Membership Inference Results (RQ4)

All attacks score the same 866 homes without solar panels (421 members, 445 non-members). Sections 6.3 and 6.4 describe the coded attacks and give the full tables.

| TPR @ 1% FPR / ROC-AUC | $\varepsilon = \infty$ (no DP) | $\varepsilon = 8$ | $\varepsilon = 1$ |
|---|---:|---:|---:|
| Loss threshold (coded) | 1.4% / 0.526 | 1.4% / 0.519 | 1.7% / 0.518 |
| 2024 minus 2023 gap (coded) | 2.9% / 0.583 | 0.0% / 0.489 | 0.2% / 0.485 |
| LLM attacker agent | 0.0% / 0.518 | 0.0% / 0.478 | 0.0% / 0.498 |
| Shadow models, auxiliary homes (coded) | 44.2% / 0.896 | 9.3% / 0.665 | 3.3% / 0.597 |
| Shadow models, candidate homes (coded) | 34.9% / 0.904 | 8.8% / 0.679 | 1.7% / 0.606 |
| *Forecaster MAE, 2024 non-members (kW)* | 0.122 | 0.130 | 0.135 |

*Sources: `docs/results/mia_baseline.csv`, `mia_agent_summary.csv`, `mia_shadow.csv` and `forecaster_mae.csv`. Guessing gives 1% and 0.50.*

**The LLM agent does not beat the coded attacks (RQ4).** The agent sees a home's error relative to the naive forecast in 2023 and in 2024 and the gap between them, next to the percentiles of known non-members. It finds no member at 1% false positives, and its ROC-AUC lies between 0.48 and 0.52, which is close to guessing. The coded gap attack reaches 0.583 without DP on the same evidence. In this setting the language model adds nothing to a simple calculation. The agent did not receive the shadow-model score, so this result does not show how it would use stronger evidence.

**The leak is strong, and only the shadow-model attack shows it.** Without DP the attack finds 44% and 35% of the members with the two sets of shadow models. DP-SGD lowers this to 9% at $\varepsilon = 8$ and to 2% to 3% at $\varepsilon = 1$, while the forecast error on unseen homes grows by 7% and 11%. Section 7.5 reports what this loss of accuracy means for the message defense.

## 7.5 Privacy–Integrity Trade-Off (RQ5)

> TODO (Caesar, after Person 1 completes the `--reference forecast_eps1` runs and `voltergeist.stats`): fill from `results/summary.csv` and `results/comparisons.csv`, and embed `docs/figures/results/privacy_integrity_tradeoff.png`.

| Reference Forecaster | MIA AUC (Baseline / Agent) | `defense_only` Acc [95% CI] | `attack_defense` ($P_m=0.5$) Acc [95% CI] | `attack_defense` ASR | McNemar $p_{\text{Holm}}$ vs. $\varepsilon=\infty$ |
|---|---:|---:|---:|---:|---:|
| `forecast` ($\varepsilon = \infty$) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | — |
| `forecast_eps1` ($\varepsilon = 1$) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
