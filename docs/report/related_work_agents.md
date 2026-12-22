# 3. Related Work

> Draft of 22 December 2026 (Caesar, attacks on agents — Section 3.1). Person 2 adds Section 3.2 (privacy, membership inference, and differential privacy) by 9 January 2027. Citation numbers follow `references.md`.

## 3.1 Attacks on LLM Agents and Power-Grid Integrity

### Resilience of LLM-based multi-agent systems

Our integrity threat model and defense architecture build directly on Huang et al. [1], who systematically studied the resilience of LLM-based multi-agent collaboration under faulty or compromised agents. They introduced **AutoInject**, which perturbs inter-agent messages to induce downstream task errors, and proposed two agentic defenses: an **Inspector** that monitors messages for anomalies and repairs suspicious content, and a **Challenger** that questions questionable decisions. Our project adapts this paradigm to a structured cyber-physical control loop and differs from [1] in three concrete ways:

1. **Coded random vs. targeted agentic attacker:** Rather than prompting an LLM to introduce free-text errors, we implement random AutoInject in deterministic code (so ground-truth field corruption is exact) and reserve an LLM attacker agent for an **adaptive** threat model that exploits knowledge of the decision rule and Inspector tolerances, upper-bounded by a coded oracle.
2. **Standalone Challenger role:** Instead of embedding challenging behavior inside each worker agent's prompt, we separate the Challenger into an independent verification agent with read access to the trusted reference and a bounded retry budget (one retry before safe `GRID` fallback).
3. **Structured numeric messages:** Because microgrid messages carry fixed numeric and categorical fields (`import_kw`, `export_kw`, `price_level`, `soc_pct`), we can score Inspector precision, recall, and F1 both at the message level and per field — a granularity that free-text multi-agent benchmarks cannot easily measure.

### False data injection in power systems vs. agentic decision chains

In power systems security, **False Data Injection Attacks (FDIAs)** were formalized by Liu, Ning, and Reiter [5], who showed that an adversary knowing the grid's measurement topology can craft stealthy meter perturbations that bypass residual-based bad-data detection in state estimators. Voltergeist studies an analogous attack family in a newer operational layer: instead of linear state estimation, the target is an **LLM multi-agent decision chain**. Our adaptive attacker agent (and its coded oracle upper bound) is the direct agentic analogue of a stealthy FDIA — crafting minimal numeric shifts that stay strictly inside the Inspector's tolerances while flipping the coordinator's discrete battery action.

### Operational risks of LLM agents in energy and beyond

Recent work has begun applying multi-agent LLMs to power-system tasks such as violation detection and remediation (*Grid-Agent* [27]) and stochastic unit commitment under renewable uncertainty [28]. At the same time, security analyses highlight severe control-plane weaknesses in agentic deployments: prompt injection remains the top risk in the OWASP Top 10 for LLM Applications, while excessive agency climbed from sixth to third place in the 2026 edition [29], [30]. Real-world evaluations also demonstrate that weakly isolated agents can bypass environment boundaries [31]. Crucially, cryptographic message signing alone does not eliminate this threat class: while signatures detect tampering in transit by an external eavesdropper, a compromised or prompt-injected sender agent can legitimately sign false sensor readings. Defense-in-depth therefore requires independent verification against physical or learned reference signals — which in turn exposes the coupling with forecasting privacy examined in Section 3.2 and Section 4.

## 3.2 Privacy, Membership Inference, and Differential Privacy

> TODO (Person 2, due 9 January 2027): Related work on membership inference attacks [2], [3], black-box leakage from smart-grid forecasting models [25], differential privacy via DP-SGD [4] / Opacus [33], and the privacy–accuracy trade-off in load forecasting [26].
