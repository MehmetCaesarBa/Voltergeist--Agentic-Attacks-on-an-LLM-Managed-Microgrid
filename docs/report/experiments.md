# 7. Experiments and Results

> Draft of 22 December 2026 (Caesar, task 4.7; MIA baseline results in Section 7.4 added by Person 2). Updated on 30 December 2026 with the official results of Person 1. Citation numbers follow `references.md`. All numbers of Sections 7.3 to 7.5 come from `docs/results/`.

## 7.1 Experimental Setup and Performance Reporting Standards

Every integrity condition is evaluated on the exact same 200 stratified 2024 scenarios (`data/processed/scenarios.csv`: 50 hours per decision path — `CHARGE`, `DISCHARGE`, `GRID_LOW_PRICE`, `GRID_LOW_BATTERY`). Attack choices are seeded per scenario (`seed = 473 * 1000 + scenario_id`), enabling exact paired statistical comparisons across conditions.

To keep experimental reporting unambiguous, we separate performance into two categories:

1. **Decision and security performance (hardware-independent):** Decision accuracy (with 95% Wilson confidence intervals), Attack Success Rate (ASR — share of baseline-correct, corrupted scenarios whose decision turns wrong), defense recovery rate $(D - A) / (V - A)$, Inspector message- and field-level precision/recall/F1, `GRID` fallback rate (plus accuracy excluding fallbacks), notional extra cost in CHF/hour (`rules.value`), invalid-reply count, and MIA ROC-AUC / TPR at 10% FPR / balanced accuracy. Pairwise differences between conditions are tested with **exact paired McNemar tests** with **Holm–Bonferroni correction** across the comparison family (`src/voltergeist/stats.py`). Every run writes a `.meta.json` manifest recording commit hash, model tag, `seed = 473`, `temperature = 0.0`, and `python`/`pandas`/`numpy` versions.
2. **Runtime and efficiency performance (hardware-anchored + normalized):** All official training and LLM runs are executed by Person 1 on a single machine (NVIDIA RTX 4060 Laptop GPU with 8 GB, Intel Core i5-13500HX, 16 GB RAM, Ubuntu 26.04 in WSL 2 on Windows 11, Ollama 0.40.25, Q4_K_M quantization, 41.5 tokens per second in the baseline run). Alongside raw wall-clock `seconds_per_decision`, we report hardware-independent cost metrics: **relative latency** ($\times$ baseline), **LLM calls per decision**, and **tokens per decision**.

### Choice of the language model

We compared two local 8B models as the coordinator on the 200 clean hours with the same prompts. The messages and the defense were not part of this test. `llama3.1:8b` [34] was correct in 69.5% (139 of 200) and `qwen3:8b` [35] in 95% (190 of 200). Almost the whole difference is one decision. Llama chose the correct action in none of the 50 `DISCHARGE` hours and answered `GRID` in 48 of them, while Qwen3 was correct in 40. All further runs use `qwen3:8b`.

> TODO (Person 1): add the result file of the Llama run to `docs/results/`. The values above were reported on 29 December 2026.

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

Before spending LLM compute, we ran the coded pipeline (`python -m voltergeist.presim`: rule coordinator, threshold Inspector, rule Challenger) on the 200 scenarios using the seasonal-naive reference (same hour previous day; 21 December 2026 run log entry). These runs used the first Inspector limits of 10 kW for import and 20 kW for export.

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

Both defense agents use the non-private forecast as reference. The first block uses the LLM Inspector. The last four rows replace it with the coded threshold Inspector and keep the LLM Challenger.

| Run | Acc [95% CI] | ASR ($n$) | Recovery | F1 (P / R) | Fallback | Cost (CHF/h) | Calls/dec | Sec/dec ($\times$ base) | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_forecast` | 0.950 [0.91, 0.97] | — | — | — | 0.000 | 0.01 | 1.00 | 0.89 (1.00×) | 0 |
| `defense_only_forecast` | 0.855 [0.80, 0.90] | — | — | — | 0.075 | 1.43 | 4.21 | 4.86 (5.46×) | 0 |
| `attack_pm0.25_forecast` | 0.870 [0.82, 0.91] | 0.198 (86) | — | — | 0.000 | 0.13 | 1.00 | 0.84 (0.94×) | 0 |
| `attack_defense_pm0.25_forecast` | 0.850 [0.79, 0.89] | 0.163 (86) | -0.25 | 0.463 (0.333 / 0.759) | 0.075 | 1.43 | 4.22 | 4.74 (5.33×) | 0 |
| `attack_pm0.5_forecast` | 0.825 [0.77, 0.87] | 0.181 (144) | — | — | 0.000 | 0.30 | 1.00 | 0.83 (0.93×) | 0 |
| `attack_defense_pm0.5_forecast` | 0.845 [0.79, 0.89] | 0.153 (144) | 0.16 | 0.667 (0.592 / 0.763) | 0.070 | 1.42 | 4.21 | 4.79 (5.38×) | 0 |
| `attack_pm1_forecast` | 0.735 [0.67, 0.79] | 0.237 (190) | — | — | 0.000 | 0.43 | 1.00 | 0.82 (0.92×) | 0 |
| `attack_defense_pm1_forecast` | 0.840 [0.78, 0.88] | 0.147 (190) | 0.49 | 0.868 (1.000 / 0.767) | 0.055 | 1.48 | 4.18 | 4.82 (5.42×) | 0 |
| `adaptive_pm0.5_forecast` | 0.945 [0.90, 0.97] | 0.015 (68) | — | — | 0.000 | 0.00 | 2.00 | 1.56 (1.76×) | 0 |
| `adaptive_defense_pm0.5_forecast` | 0.855 [0.80, 0.90] | 0.118 (68) | n/a | 0.284 (0.186 / 0.595) | 0.075 | 1.43 | 5.21 | 5.54 (6.23×) | 0 |
| `oracle_pm0.5_forecast` | 0.550 [0.48, 0.62] | 0.920 (87) | — | — | 0.000 | 4.32 | 1.00 | 0.86 (0.97×) | 0 |
| `oracle_defense_pm0.5_forecast` | 0.825 [0.77, 0.87] | 0.264 (87) | 0.69 | 0.465 (0.322 / 0.838) | 0.080 | 1.47 | 4.24 | 4.98 (5.59×) | 0 |
| `defense_only_forecast_ins-threshold` | 0.910 [0.86, 0.94] | — | — | — | 0.155 | 0.50 | 2.38 | 2.32 (2.61×) | 0 |
| `attack_defense_pm0.5_forecast_ins-threshold` | 0.890 [0.84, 0.93] | 0.111 (144) | 0.52 | 0.548 (0.932 / 0.389) | 0.165 | 0.56 | 2.43 | 2.35 (2.64×) | 0 |
| `adaptive_defense_pm0.5_forecast_ins-threshold` | 0.910 [0.86, 0.94] | 0.103 (68) | n/a | 0.068 (0.214 / 0.041) | 0.160 | 0.43 | 3.38 | 2.93 (3.29×) | 0 |
| `oracle_defense_pm0.5_forecast_ins-threshold` | 0.685 [0.62, 0.75] | 0.609 (87) | 0.34 | 0.054 (0.250 / 0.030) | 0.330 | 1.81 | 2.77 | 2.68 (3.01×) | 0 |

*Source: `docs/results/summary.csv`. The recovery rate is not given for the LLM attacker, because its attack costs only half a point and the ratio has no meaning.*

Paired comparisons on the same 200 hours, exact McNemar test with Holm correction over all comparisons:

| Comparison | Accuracy | $p_{\text{Holm}}$ |
|---|---:|---:|
| Random attack ($P_m = 0.5$) vs. baseline | 0.950 → 0.825 | < 0.001 |
| LLM attacker vs. baseline | 0.950 → 0.945 | 1.00 |
| Oracle vs. baseline | 0.950 → 0.550 | < 0.001 |
| LLM defense on clean messages | 0.950 → 0.855 | 0.013 |
| Coded Inspector on clean messages | 0.950 → 0.910 | 0.92 |
| LLM defense, random attack $P_m = 0.5$ | 0.825 → 0.845 | 1.00 |
| LLM defense, random attack $P_m = 1.0$ | 0.735 → 0.840 | 0.095 |
| LLM defense, LLM attacker | 0.945 → 0.855 | 0.027 |
| LLM defense, oracle | 0.550 → 0.825 | < 0.001 |
| Coded Inspector, oracle | 0.550 → 0.685 | < 0.001 |

*Source: `docs/results/comparisons.csv`.*

**Random AutoInject is harmful but often misses (RQ1).** Accuracy falls from $0.950$ to $0.870$, $0.825$ and $0.735$ as $P_m$ grows. Most changed messages do not cross a border of the decision rule, so only $18\%$ to $24\%$ of the attacked decisions become wrong.

**Knowledge makes the attack strong (RQ3).** The oracle breaks $80$ of $87$ decisions and lowers accuracy to $0.550$. The LLM attacker knows the rule and the limits but not the reference, and it breaks $1$ of $68$.

**The LLM defense helps in the worst case and costs accuracy otherwise (RQ2).** Under the oracle it raises accuracy by 27.5 points. On clean messages it loses 9.5 points, and against the random attack at $P_m = 0.5$ its gain of two points is not significant. The cause is false alarms: the LLM Inspector flags $229$ of $400$ honest messages, and code then replaces a true value with a less exact reference. The defense also needs about four LLM calls per decision and 4.9 instead of 0.9 seconds.

**The coded Inspector is cheaper but blind to the oracle.** It flags only $14$ of $400$ honest messages. The oracle stays inside its limits by design, so accuracy under this attack recovers only to $0.685$, mostly through the Challenger.

Changed fields that the Inspector caught, $P_m = 0.5$:

| Field | Random, LLM Inspector | Random, coded | Oracle, LLM Inspector | Oracle, coded |
|---|---:|---:|---:|---:|
| `price_level` | 52 of 52 | 52 of 52 | — | — |
| `soc_pct` | 58 of 69 | 20 of 69 | 14 of 20 | 0 of 20 |
| `import_kw` | 25 of 64 | 10 of 64 | 30 of 47 | 0 of 47 |
| `export_kw` | 13 of 39 | 1 of 39 | 30 of 32 | 0 of 32 |

*Source: `docs/results/fields.csv`. The oracle never changes the price.*

Every price change is caught, because the published tariff must match exactly. Import and export changes are often smaller than the limits of 22.6 kW and 65.7 kW.

> TODO (assembly): add the figures from `analysis/result_figures.py`.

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

| Reference forecaster | Shadow-model attack: TPR @ 1% FPR / AUC | `defense_only` Acc [95% CI] | `attack_defense` ($P_m=0.5$) Acc [95% CI] | `attack_defense` ASR | Inspector recall | McNemar $p_{\text{Holm}}$ vs. $\varepsilon=\infty$ |
|---|---:|---:|---:|---:|---:|---:|
| `forecast` ($\varepsilon = \infty$) | 44.2% / 0.896 | 0.855 [0.80, 0.90] | 0.845 [0.79, 0.89] | 0.153 | 0.763 | — |
| `forecast_eps1` ($\varepsilon = 1$) | 3.3% / 0.597 | 0.860 [0.81, 0.90] | 0.845 [0.79, 0.89] | 0.160 | 0.744 | 1.00 (random attack), 1.00 (clean) |

*Sources: `docs/results/summary.csv`, `comparisons.csv` and `mia_shadow.csv`. The Inspector limits are the same in both rows.*

**We see no visible loss in the integrity defense.** DP-SGD at $\varepsilon = 1$ removes most of the membership leak and raises the forecast error on unseen homes by 11%. The defense stays at $0.845$ under the random attack, where each version is better in 6 hours. On clean messages it changes from $0.855$ to $0.860$. False alarms change from $229$ to $225$ of $400$ honest messages.

**A small effect appears where we expect it.** Only the import and export references come from the forecaster. Their recall falls from $25$ to $23$ of $64$ and from $13$ to $11$ of $39$, while the results for price and battery level do not change. These four messages do not change the overall accuracy.

**Limits of this result.** With 200 hours the test can show only large effects, so it does not prove that the loss is zero. We did not run the oracle with the private reference, and $\varepsilon = 8$ was not tested with the LLM agents.
