# 9. Conclusion and Future Work

> Draft of 22 December 2026 (Caesar, task 4.7). Updated on 30 December 2026 with the official results in `docs/results/`.

## 9.1 Conclusion

We designed and evaluated **Voltergeist**, a multi-agent microgrid testbed built on real 2023–2024 Swiss smart-meter and dynamic-tariff data, to examine both integrity and privacy attacks carried out by adversarial agents within one coupled system.

Our work delivers three concrete outcomes:

1. **Structured cyber-physical multi-agent benchmark:** By casting microgrid dispatch as structured JSON messages over real EKZ readings with a deterministic ground-truth policy, Voltergeist enables exact per-message and per-field evaluation of AutoInject attacks and Inspector + Challenger defenses alongside rigorous paired statistical testing (Wilson CIs, McNemar with Holm correction).
2. **Comparison of agentic attackers against coded baselines:** Knowledge matters more than the use of an LLM. The coded oracle lowers correct decisions from $95\%$ to $55\%$, random AutoInject to $82.5\%$, and the LLM attacker only to $94.5\%$. Inspector and Challenger bring accuracy under the oracle back to $82.5\%$ at the cost of 9.5 points on clean messages. For membership inference, the loss threshold [3] finds $1.4\%$ of the training homes at $1\%$ false positives and the LLM agent none, while shadow models [48] find $44\%$.
3. **Measurement of the privacy–integrity trade-off:** DP-SGD at $\varepsilon = 1$ reduces the shadow-model attack from $44\%$ to $3\%$ and raises the forecast error on unseen homes by $11\%$. With this forecast as the reference, the defense is correct in $84.5\%$ of the hours under the random attack, the same as without DP. With 200 hours we can exclude a large loss but not a small one.

## 9.2 Future Work

Several natural extensions fall outside the scope of this course project and offer promising directions for follow-up research:

- **Closed-loop multi-hour horizons:** Extending evaluation from isolated hourly decisions to continuous 24-hour or multi-week rollouts where corrupted decisions propagate through battery state of charge and cumulative energy cost.
- **User-level differential privacy and adaptive threshold calibration:** Replacing window-level DP-SGD with household-level DP accounting, and evaluating seasonally adaptive or relative-plus-floor Inspector thresholds co-designed with each privacy budget.
- **Richer attack surfaces and topologies:** Evaluating *AutoTransform*-style attacks, multi-step prompt injection on free-text explanations, richer per-household feature queries for the MIA agent, alternative multi-agent topologies, and physical distribution-network power-flow constraints.
- **Cross-dataset and cross-model replication:** Replicating the benchmark on older public smart-meter datasets (e.g., Ausgrid) and across larger or reasoning-tuned LLMs to separate model-capacity effects from structural defense limits.
