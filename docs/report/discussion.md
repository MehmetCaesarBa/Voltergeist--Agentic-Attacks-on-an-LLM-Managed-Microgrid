# 8. Discussion and Limitations

> Draft of 22 December 2026 (Caesar, task 4.7). Energy domain limitations (`docs/report/limitations.md`, written by Person 3) merge directly into Section 8.2 during final report assembly. Citation numbers follow `references.md`.

## 8.1 Security and Design Implications

1. **Defense strength is bounded by reference quality.** Our pre-simulation already establishes a central structural result: when the reference used by the Inspector and Challenger disagrees with ground truth, the defense harms clean operation (`defense_only` accuracy drops to $0.880$ with the naive reference). In agentic cyber-physical systems, verification agents do not create ground truth out of thin air — they transfer trust from the message channel to the reference model.
2. **Static thresholds face both adaptive evasion and seasonal mismatch.** As the oracle results show (Section 7.2), any fixed tolerance window leaves a stealthy corridor around decision boundaries (`export_kw == import_kw` and `soc_pct == 30` or `95`). In addition, Person 3's seasonal analysis (`docs/ENERGY_REVIEW.md`) demonstrates that fixed absolute kW thresholds interact asymmetrically with relative ($10\text{–}50\%$) perturbations across winter and summer load regimes. Practical deployments should combine seasonally calibrated or relative-plus-floor thresholds with independent sanity checks (such as physical ramp-rate bounds).
3. **Why signing alone is insufficient — and what Inspector + Challenger actually add.** Cryptographic authentication prevents outside interception but cannot stop a compromised or prompt-injected agent from emitting false data under its own valid identity. Cross-checking messages against a physical or statistical reference catches gross anomalies, while separating the Challenger prevents a single corrupted reasoning step from executing unchecked — at the measurable cost of extra LLM calls, latency, and occasional safe `GRID` fallbacks.
4. **The privacy–integrity coupling (RQ5).** `[TBD — interpret exact official ΔAcc and ΔAUC from Section 7.5 once Person 1's runs complete.]` Even conceptually, this coupling highlights an important lesson for privacy-enhancing technologies in critical infrastructure: differential privacy protects individual households from membership leakage, but when the private model feeds an operational anomaly detector, privacy noise can directly erode integrity protection unless thresholds or architectures account for the wider error distribution.
5. **LLM agents vs. statistical baselines (RQ4).** Because the LLM MIA agent in its current scalar-error formulation observes only each household's mean absolute error plus auxiliary non-member quantiles, information-theoretically it cannot exceed the optimal 1D monotone threshold (`-error`) in ROC-AUC; its evaluation tests whether a general-purpose LLM agent can approximate calibrated statistical inference from distributional summaries without hand-coded decision boundaries.

## 8.2 System, Experimental, and Energy Limitations

### Agentic and privacy-experiment limitations

- **Single local 8B model family.** All official LLM runs use one locally hosted 8B model (`llama3.1:8b` [34]) at `temperature = 0`. Larger frontier models or reasoning-enabled models may exhibit different instruction-following accuracy, adaptive-attack creativity, and defense calibration.
- **Window-level vs. household-level differential privacy.** Opacus DP-SGD (`make_private_with_epsilon`) bounds the contribution of a single 7-day training window, not an entire household contributing ~358 overlapping windows across 2023. Achieving strict user-level differential privacy would require grouping or bounding per-household gradient contributions and would incur a larger utility penalty.
- **Independent single-hour scenarios.** Each of the 200 test scenarios evaluates one isolated hourly decision against a fixed state of charge. In continuous closed-loop operation, a single wrong `CHARGE` or `DISCHARGE` shifts subsequent hours' state of charge, potentially compounding or dampening attack impact over multi-hour windows.
- **Fixed thresholds across privacy levels.** Holding the $\varepsilon = \infty$ Inspector thresholds fixed under the $\varepsilon = 1$ forecaster isolates the unmitigated impact of adding DP to an existing integrity pipeline; re-tuning thresholds for $\varepsilon = 1$ would reduce false alarms at the expense of even lower recall against small corruptions.

### Energy domain limitations

> Merged from `docs/report/limitations.md` (Person 3, task 3.7): simulated 100 kWh / 50 kW lossless battery, non-colocated 30-home all-PV sample from one Swiss utility, net-only meter readings, constructed tariff mix / notional decision value, and hourly averaging.

## 8.3 Ethics and Responsible Research

All attacker agents operate strictly on a local Ollama model with no internet, shell, or external tool access, targeting only our own simulator and forecaster. Household meter profiles come from a public, de-identified CC BY 4.0 dataset [7], [8]; we perform no re-identification or external linkage, publish only aggregate statistics, and define "membership" solely with respect to our own trained forecasting models. Raw meter data is never committed to the repository.
