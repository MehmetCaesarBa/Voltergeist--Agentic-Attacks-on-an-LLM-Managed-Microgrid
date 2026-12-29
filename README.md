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
ollama pull qwen3:8b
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

## Demo

A short demonstration on 4 test hours, one for each path of the decision rule. Run it from the repository root in PowerShell, after the setup above. `--pm 1` means that the attacker may change every message.

**With LLM agents** (needs Ollama with `qwen3:8b`, and `data/processed/messages.jsonl` from `--make-messages`):

```powershell
python -m voltergeist.run --condition baseline --reference forecast --limit 4
python -m voltergeist.run --condition oracle --pm 1 --reference forecast --limit 4
python -m voltergeist.run --condition oracle_defense --pm 1 --reference forecast --limit 4
```

**Without Ollama** (the same pipeline with coded agents, takes a few seconds):

```powershell
python -m voltergeist.run --condition baseline --reference forecast --limit 4 --coordinator rule --rule-messages
python -m voltergeist.run --condition oracle --pm 1 --reference forecast --limit 4 --coordinator rule --rule-messages
python -m voltergeist.run --condition oracle_defense --pm 1 --reference forecast --limit 4 --coordinator rule --inspector threshold --challenger rule --rule-messages
```

Expected accuracy without Ollama: 1.000 without attack, 0.000 under the oracle attack, 0.500 with the defense.

**Show what happened in each hour.** `gold` is the correct action, `decision` is the chosen one, and `changes` lists the old and new values:

```powershell
Get-Content results\oracle_pm1*_n4.jsonl | ConvertFrom-Json | Format-List gold, decision, changes
Get-Content results\oracle_defense_pm1*_n4.jsonl | ConvertFrom-Json | Format-List gold, decision, flagged_fields, fallback, changes
```

Finished hours are skipped when a command runs again. Delete the demo files before you repeat it:

```powershell
Remove-Item results\*_n4.*
```

## Results so far

Official runs by Person 1, 26 to 29 December 2026, model `qwen3:8b` with thinking off, 200 test hours of 2024. All result tables are in [`docs/results/`](docs/results/).

Share of correct decisions, with half of the messages attacked:

| | No defense | LLM Inspector and Challenger | Coded Inspector, LLM Challenger |
|---|---|---|---|
| No attack | 95% | 85.5% | 91% |
| Random AutoInject | 82.5% | 84.5% | 89% |
| LLM attacker | 94.5% | 85.5% | 91% |
| Oracle, knows the reference | 55% | 82.5% | 68.5% |

Membership inference with shadow models (`mia_shadow.py`), and the price in forecast error on homes the model never saw:

| | No DP | ε = 8 | ε = 1 |
|---|---|---|---|
| Training homes found at 1% false positives | 44.2% | 9.3% | 3.3% |
| Forecast error (MAE, kW), "same hour yesterday" is 0.148 | 0.122 | 0.130 | 0.135 |

With the ε = 1 forecast as reference, the LLM defense stays at 84.5% under the random attack and changes from 85.5% to 86% without attack. We saw no visible loss.

Model choice: on the same 200 hours without attack, `llama3.1:8b` was correct in 69.5% (139 of 200) and `qwen3:8b` in 95% (190 of 200). The Llama value was reported by Person 1 on 29 December; its result file is not in `docs/results/` yet.

`pytest -q` passes all 31 tests.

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
| `src/voltergeist/thresholds.py` | Inspector limits from the forecast error | done | Person 2 |
| `src/voltergeist/mia.py` | Membership inference baseline | done | Person 2 |
| `src/voltergeist/mia_shadow.py` | Membership inference with shadow models (LiRA) | done | Caesar |
| `docs/RUNBOOK.md` | Every run in order, with checks | done | Person 1 runs it |

## Ethics

Attacker agents run only on a local Ollama model with no web or shell tools, against our own simulator and forecaster. The household data is public and de-identified. We do not link households to outside sources or publish per-household profiles. See the ethics section of the proposal.

## References

- Huang et al., *On the Resilience of LLM-Based Multi-Agent Collaboration with Faulty Agents*, ICML 2025.
- Kaiser, Kreft, González Vayá, Hug, *Dataset on residential electricity load profiles in Switzerland*, arXiv:2607.19294, 2026.
- Shokri et al., *Membership Inference Attacks Against Machine Learning Models*, IEEE S&P 2017.
- Abadi et al., *Deep Learning with Differential Privacy*, ACM CCS 2016.
- Liu, Ning, Reiter, *False Data Injection Attacks against State Estimation in Electric Power Grids*, ACM CCS 2009.
