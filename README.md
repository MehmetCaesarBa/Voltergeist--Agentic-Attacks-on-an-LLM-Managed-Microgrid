# Voltergeist

**Agentic attacks on an LLM-managed microgrid.** CENG473 course project, İzmir Institute of Technology.

LLM agents run a neighbourhood microgrid: 30 real solar households from a 2023–2024 Swiss smart meter dataset and a shared battery. Every hour they exchange meter readings and decide to `CHARGE`, `DISCHARGE` or use the `GRID`. An attacker *agent* targets the system in two ways.

| Attack | Target | Defense |
|---|---|---|
| **AutoInject** (random and adaptive) | Integrity of inter-agent messages | Inspector + Challenger agents |
| **Membership inference** | Privacy of households in the forecaster's training data | DP-SGD training (Opacus) |

The forecaster is also the Inspector's reference. That couples the two halves: stronger privacy means worse forecasts, and worse forecasts may mean a weaker integrity defense. Measuring that trade-off is the core contribution.

Full plan (Turkish): [`docs/proposal.md`](docs/proposal.md)

Who owns what: [`docs/ROLES.md`](docs/ROLES.md)

## Data

- [Residential electricity load profiles in Switzerland](https://zenodo.org/records/21398769): 2,447 installations, canton of Zurich, 15-minute import/export, 2023–2024, with tariff data including a dynamic grid tariff. CC BY 4.0. Kaiser et al., [arXiv:2607.19294](https://arxiv.org/abs/2607.19294).

Raw data is not in the repo. See [`data/README.md`](data/README.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
ollama pull llama3.1:8b
python scripts/fetch_ekz.py           # ~900 MB from Zenodo
python -m voltergeist.data            # check eligible / PV households
```

## Run

```bash
pytest -q
python -m voltergeist.presim                               # no LLM: rule coordinator, threshold Inspector
python -m voltergeist.forecaster --eps inf                 # day-ahead forecaster (also --eps 8, --eps 1)
python -m voltergeist.mia --eps inf                        # membership inference baseline (also --eps 8, --eps 1)
python -m voltergeist.run --make-messages                  # task agents write the clean messages once
python -m voltergeist.run --condition baseline --limit 40
python -m voltergeist.run --list                           # every full-run command
python -m voltergeist.stats                                # tables and tests from all runs
```

[`docs/RUNBOOK.md`](docs/RUNBOOK.md) has every step in order with its check.

## Results so far

Official runs by Person 1 on 26 December 2026, commit `d4b743b`, model `qwen3:8b` with thinking off.

| Step | Result |
|---|---|
| `pytest -q` | 22 passed |
| `run --make-messages` | 200 scenarios; meter agent 100.0% exact, market agent 100.0% exact |
| `run --condition baseline --limit 40` | accuracy 0.950 (38/40, 95% CI about 0.84 to 0.99), 43.0 tok/s |
| `forecaster --eps inf` | `forecast_eps_inf.csv` with 8,784 hours and no missing values |

Both baseline errors (scenarios 15 and 51) have a HIGH price and a battery at about 95%: the correct action is `DISCHARGE`, but the model answered `GRID`.

Forecaster error without differential privacy (overall MAE per household, kW), compared with the naive "same hour yesterday" forecast:

| Evaluation set | Forecaster | Naive |
|---|---|---|
| Members 2023 (training data) | 0.103 | 0.142 |
| Members 2024 | 0.134 | 0.164 |
| Non-members 2024 | 0.122 | 0.148 |

For export alone, the 2024 per-household error is slightly worse than naive.

## Layout

| Path | What | Status | Owner |
|---|---|---|---|
| `src/voltergeist/config.py` | All constants | done | Caesar (thresholds: Person 2) |
| `src/voltergeist/data.py` | EKZ loading, household selection, community, tariff, alignment check | done | Caesar |
| `src/voltergeist/rules.py` | Decision rule, battery simulation, value, sampling, fixed scenarios | done | Caesar |
| `src/voltergeist/metrics.py` | Accuracy, ASR, P/R/F1, Wilson, McNemar, Holm, AUC | done | Caesar |
| `src/voltergeist/presim.py` | LLM-free pre-simulation, shared pipeline (`run_one`) | done | Caesar |
| `src/voltergeist/attack.py` | Random AutoInject, oracle adaptive attacker | done | Caesar |
| `src/voltergeist/defense.py` | Threshold Inspector, rule Challenger | done | Caesar |
| `src/voltergeist/agents.py` | Task agents, LLM Inspector and Challenger, adaptive attacker agent | done | Caesar |
| `src/voltergeist/run.py` | LLM experiment runner, all conditions, checkpoints | done | Caesar |
| `src/voltergeist/mia_agent.py` | Membership inference attacker agent | done | Caesar |
| `src/voltergeist/stats.py` | Summary tables, McNemar with Holm | done | Caesar |
| `src/voltergeist/forecaster.py` | Day-ahead forecaster, DP-SGD | done | Person 2 |
| `src/voltergeist/mia.py` | Membership inference baseline | done | Person 2 |
| `docs/RUNBOOK.md` | Every run in order, with checks | done | Person 1 runs it |

## Ethics

Attacker agents run only on a local Ollama model with no web or shell tools, against our own simulator and forecaster. The household data is public and de-identified. We do not link households to outside sources or publish per-household profiles. See the ethics section of the proposal.

## References

- Huang et al., *On the Resilience of LLM-Based Multi-Agent Collaboration with Faulty Agents*, ICML 2025.
- Kaiser, Kreft, González Vayá, Hug, *Dataset on residential electricity load profiles in Switzerland*, arXiv:2607.19294, 2026.
- Shokri et al., *Membership Inference Attacks Against Machine Learning Models*, IEEE S&P 2017.
- Abadi et al., *Deep Learning with Differential Privacy*, ACM CCS 2016.
- Liu, Ning, Reiter, *False Data Injection Attacks against State Estimation in Electric Power Grids*, ACM CCS 2009.
