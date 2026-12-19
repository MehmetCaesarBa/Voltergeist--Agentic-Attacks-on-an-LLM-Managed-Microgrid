# Voltergeist

**Agentic attacks on an LLM-managed microgrid.** CENG473 course project, İzmir Institute of Technology.

LLM agents run a neighbourhood microgrid: 30 real solar homes from the Ausgrid dataset and a shared battery. Every hour they exchange messages and decide to `CHARGE`, `DISCHARGE` or use the `GRID`. An attacker *agent* targets the system in two ways.

| Attack | Target | Defense |
|---|---|---|
| **AutoInject** (random and adaptive) | Integrity of inter-agent messages | Inspector + Challenger agents |
| **Membership inference** | Privacy of households in the forecaster's training data | DP-SGD training (Opacus) |

The forecaster is also the Inspector's reference. That couples the two halves: stronger privacy means worse forecasts, and worse forecasts may mean a weaker integrity defense. Measuring that trade-off is the core contribution.

Full plan (Turkish): [`docs/proposal.md`](docs/proposal.md)

## Data

- [Ausgrid Solar Home Electricity Data](https://www.ausgrid.com.au/Industry/Our-Research/Data-to-share/Solar-home-electricity-data): 300 homes, Sydney area, half-hourly, Jul 2010 – Jun 2013, CC BY. Ratnam et al., 2017.
- [AEMO aggregated price and demand](https://aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data): NSW1 half-hourly spot price.

Raw data is not in the repo. See [`data/README.md`](data/README.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
ollama pull llama3.1:8b
python scripts/fetch_aemo.py          # Ausgrid files: manual download, see data/README.md
```

## Run

```bash
python -m voltergeist.presim                          # no LLM: rule coordinator, threshold Inspector
python -m voltergeist.run --condition baseline --limit 40
pytest -q
```

## Layout

| Path | What | Status | Owner |
|---|---|---|---|
| `src/voltergeist/config.py` | All constants | done | all |
| `src/voltergeist/data.py` | Ausgrid + AEMO loading, community, alignment check | done | A |
| `src/voltergeist/rules.py` | Decision rule, battery simulation, value, sampling | done | A |
| `src/voltergeist/metrics.py` | Accuracy, ASR, P/R/F1, Wilson, McNemar, Holm, AUC | done | A |
| `src/voltergeist/forecaster.py` | Day-ahead forecaster, DP-SGD | interface | A |
| `src/voltergeist/agents.py` | AutoGen + Ollama agents and prompts | coordinator done | B |
| `src/voltergeist/run.py` | LLM experiment runner with checkpoints | baseline only | B |
| `src/voltergeist/attack.py` | Random AutoInject, oracle adaptive attacker | done | C |
| `src/voltergeist/mia.py` | Membership inference attacks | interface | C |
| `src/voltergeist/defense.py` | Threshold Inspector, rule Challenger | done | D |
| `src/voltergeist/presim.py` | LLM-free pre-simulation | done | all |

## Ethics

Attacker agents run only on a local Ollama model with no web or shell tools, against our own simulator and forecaster. The household data is public and de-identified. We do not use postcodes, link households to outside sources, or publish per-household profiles. See the ethics section of the proposal.

## References

- Huang et al., *On the Resilience of LLM-Based Multi-Agent Collaboration with Faulty Agents*, ICML 2025.
- Ratnam et al., *Residential load and rooftop PV generation: an Australian distribution network dataset*, IJSE 2017.
- Shokri et al., *Membership Inference Attacks Against Machine Learning Models*, IEEE S&P 2017.
- Abadi et al., *Deep Learning with Differential Privacy*, ACM CCS 2016.
- Liu, Ning, Reiter, *False Data Injection Attacks against State Estimation in Electric Power Grids*, ACM CCS 2009.
