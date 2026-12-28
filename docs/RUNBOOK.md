# Runbook

Every training job and experiment, in order, with the check that tells you it worked. Run each command from the repository root with the virtual environment active. Log every run in the run log of the plan document.

## Before every run

1. `git pull` on the `main` branch.
2. Write down the commit: `git rev-parse --short HEAD`.
3. For LLM runs, check that Ollama is running: `ollama list` must show `qwen3:8b` (the team's chosen model; thinking is turned off in code via `OLLAMA_THINK = False`).

If a command stops with an error, copy the last 20 lines into the group chat and do not change any code. A stopped LLM run continues from where it stopped when you run the same command again.

## One-time setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
ollama pull qwen3:8b
python scripts/fetch_ekz.py        # skip if data/raw/ekz/metadata.csv already exists
```

## Steps

| # | Command | Output | Check |
| --- | --- | --- | --- |
| 1 | `pytest -q` | test summary | Ends with `passed` and no `failed` |
| 2 | `python -m voltergeist.presim` | `results/presim_summary.csv`, `data/processed/scenarios.csv`, `data/processed/p_star.json` | Attack Pm 0.5 accuracy 0.880, defense only 0.905 (0.880 with the old limits of 10 and 20 kW in the design document) |
| 3 | `python -m voltergeist.forecaster --eps inf` | `results/forecaster_mae.csv`, `data/processed/forecast_eps_inf.csv` | MAE rows for members 2023, members 2024, non-members 2024 |
| 3b | `python -m voltergeist.thresholds` | printed table | The "year" row matches `INSPECTOR_THRESHOLDS` in `config.py` (22.6 and 65.7) |
| 4 | `python -m voltergeist.presim --reference forecast` | `results/presim_summary_forecast.csv` | "defense_only" accuracy higher than in step 2 |
| 5 | `python -m voltergeist.run --make-messages` | `data/processed/messages.jsonl` | Prints `messages: 200 scenarios` and both agents above 95% exact |
| 6 | `python -m voltergeist.run --condition baseline --limit 40` | `results/baseline_n40.jsonl` | 40 rows; accuracy printed (team target: at least 0.90) |
| 7 | `python -m voltergeist.run --condition attack --limit 40 --reference forecast` | `results/attack_pm0.5_forecast_n40.jsonl` | 40 rows |
| 8 | `python -m voltergeist.run --condition attack_defense --limit 40 --reference forecast` | `results/attack_defense_pm0.5_forecast_n40.jsonl` | 40 rows |
| 9 | `python -m voltergeist.forecaster --eps 8` then `--eps 1` | `data/processed/forecast_eps8.csv`, `data/processed/forecast_eps1.csv` | Two new MAE rows each |
| 10 | `python -m voltergeist.mia --eps inf`, then `8`, then `1` | `results/mia_errors_eps<eps>.csv`, `results/mia_baseline.csv` | One row per privacy level in `mia_baseline.csv`. Main score `tpr_at_1pct_fpr`, homes without solar panels. `cal_` columns use the 2024 minus 2023 gap |
| 10b | `python -m voltergeist.mia_shadow --eps inf`, then `8`, then `1`; repeat all three with `--pool candidates` | `results/mia_shadow.csv` | Six rows, `control_auc` close to 0.5 in each. Uses the saved `results/forecaster_eps*.pt`, no new forecaster training. A stopped run continues where it was. `mia_shadow_scores_*.csv` stays local |
| 11 | `python -m voltergeist.mia_agent --eps inf`, then `8`, then `1` | `results/mia_agent_eps<eps>.jsonl`, `results/mia_agent_summary.csv` | One summary row per privacy level. Needs step 10 with the current code; it stops with a message if the files are old |
| 12 | Every command printed by `python -m voltergeist.run --list` | one `results/<run>.jsonl` each | Each file has 200 rows |
| 13 | `python -m voltergeist.stats` | `results/summary.csv`, `results/summary.md`, `results/fields.csv`, `results/comparisons.csv` | One summary row per run |
| 14 | `python analysis/result_figures.py` | `docs/figures/results/*.png` | `adaptive_vs_oracle.png` and `privacy_integrity_tradeoff.png` are written |

Steps 3, 9, 10 and 10b do not need Ollama; steps 5 to 8 and 11 to 13 need Ollama. Step 12 is about 15 runs and several thousand model calls. Expect a few hours on the RTX 4060, so start it in the evening.

## Counting rows

```powershell
(Get-Content results\baseline_n40.jsonl | Measure-Object -Line).Lines     # Windows PowerShell
```

```bash
wc -l results/baseline_n40.jsonl                                           # Linux or macOS
```

## Notes

- The `--reference forecast_eps1` runs in step 12 keep the Inspector thresholds that were tuned for the forecaster without privacy. That is intended, because they measure how much a private forecaster weakens the defense.
- A run's settings and commit are saved next to its results in `results/<run>.meta.json`.
- When switching models (e.g. from `llama3.1:8b` to `qwen3:8b`), move or archive old `results/*.jsonl` files first; `run.py` refuses to resume an existing file created by a different model.
- For Slide 12 (steps 6–8), use `--reference forecast` as soon as Person 2 delivers `forecast_eps_inf.csv` (task 2.1). Run `baseline --limit 40` first to confirm accuracy with `qwen3:8b` (thinking off).
