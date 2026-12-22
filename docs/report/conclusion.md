# 9. Conclusion and Future Work

> Draft of 22 December 2026 (Caesar, task 4.7). Bracketed `[TBD]` values will be filled from Person 1's official run log before submission (13 January 2027).

## 9.1 Conclusion

We designed and evaluated **Voltergeist**, a multi-agent microgrid testbed built on real 2023–2024 Swiss smart-meter and dynamic-tariff data, to examine both integrity and privacy attacks carried out by adversarial agents within one coupled system.

Our work delivers three concrete outcomes:

1. **Structured cyber-physical multi-agent benchmark:** By casting microgrid dispatch as structured JSON messages over real EKZ readings with a deterministic ground-truth policy, Voltergeist enables exact per-message and per-field evaluation of AutoInject attacks and Inspector + Challenger defenses alongside rigorous paired statistical testing (Wilson CIs, McNemar with Holm correction).
2. **Comparison of agentic attackers against coded baselines:** Across both integrity (random AutoInject, adaptive LLM attacker, coded oracle upper bound) and privacy (LLM MIA agent vs. Yeom et al. loss-threshold baseline [3]), we quantify where agentic adversaries succeed and where defense tolerances can be bypassed (`[TBD: headline numbers for RQ1–RQ4]`).
3. **Measurement of the privacy–integrity trade-off:** Coupling a DP-SGD day-ahead forecaster directly to the Inspector's reference shows how privacy budgets ($\varepsilon \in \{\infty, 8, 1\}$) propagate from reduced membership leakage into integrity-defense accuracy and false alarms (`[TBD: headline RQ5 numbers]`).

## 9.2 Future Work

Several natural extensions fall outside the scope of this course project and offer promising directions for follow-up research:

- **Closed-loop multi-hour horizons:** Extending evaluation from isolated hourly decisions to continuous 24-hour or multi-week rollouts where corrupted decisions propagate through battery state of charge and cumulative energy cost.
- **User-level differential privacy and adaptive threshold calibration:** Replacing window-level DP-SGD with household-level DP accounting, and evaluating seasonally adaptive or relative-plus-floor Inspector thresholds co-designed with each privacy budget.
- **Richer attack surfaces and topologies:** Evaluating *AutoTransform*-style attacks, multi-step prompt injection on free-text explanations, richer per-household feature queries for the MIA agent, alternative multi-agent topologies, and physical distribution-network power-flow constraints.
- **Cross-dataset and cross-model replication:** Replicating the benchmark on older public smart-meter datasets (e.g., Ausgrid) and across larger or reasoning-tuned LLMs to separate model-capacity effects from structural defense limits.
