# Where Person 1's work stands, explained simply

28 December 2026 · Person 1 runs the experiments and writes down what happened.

## The short version

**All the big quizzes are finished.** The new AI model is good at the quiz, the cheater can hurt it, and the guards help a lot against the strongest cheater. But the guards also make mistakes when nobody cheats. The result tables are in [PR #7](https://github.com/MehmetCaesarBa/Voltergeist--Agentic-Attacks-on-an-LLM-Managed-Microgrid/pull/7), waiting for review.

## What the project does

Picture 30 houses with solar panels sharing one big battery. Every hour, a team of AI helpers picks one move:

- **CHARGE**: fill the battery.
- **DISCHARGE**: use the battery.
- **GRID**: leave the battery alone.

A simple rule tells us the right answer, so we can grade the helpers like a quiz. Then a cheater changes the helpers' notes, and we see how many answers go wrong. Last, guards try to catch the cheater.

## What we found

Every quiz has the same 200 questions. The table shows how many answers were right. "Pm" is how often the cheater tries to change a note.

| Who is cheating? | No guards | With guards |
|---|---|---|
| Nobody | 95.0% | 85.5% |
| Random cheater, pm 0.25 | 87.0% | 85.0% |
| Random cheater, pm 0.5 | 82.5% | 84.5% |
| Random cheater, pm 1 | 73.5% | 84.0% |
| AI cheater, pm 0.5 | 94.5% | 85.5% |
| Perfect cheater (oracle), pm 0.5 | 55.0% | 82.5% |

- **The AI helpers are good now.** `qwen3:8b` gets 95% right without a cheater. Our target was 90%.
- **The guards clearly help only against the perfect cheater.** Against the random cheater at pm 1 they also look useful, but we cannot be sure: the result just misses our test (corrected p = 0.052).
- **The guards cost something.** When nobody cheats, they make the score 9.5 points worse, because they sometimes stop honest notes.
- **The AI cheater is weak.** It lowers the score by only half a point.
- **The private forecaster did not visibly weaken the guards.** We found no significant difference between `eps 1` and no privacy.

### Can someone find out whose data we used?

We trained the forecaster on data from some homes. A spy then tries to guess which homes those were. A score of 0.5 is the same as flipping a coin, and 1.0 is always right.

| Privacy level | AI spy | Best simple spy |
|---|---|---|
| None (`eps inf`) | 0.52 | 0.58 |
| Medium (`eps 8`) | 0.48 | 0.52 |
| Strong (`eps 1`) | 0.50 | 0.52 |

The spies are close to coin flipping, even without privacy protection. "Best simple spy" is the highest score of the main and calibrated attacks in `mia_baseline.csv`.

## What we need to continue

- **Everyone:** review and merge PR #7.
- **Caesar and Person 2:** the guards stop too many honest notes. Please decide if we explain this in the report or change something. A change means running the guard quizzes again.
- **Report and slides:** please use the 200-question numbers. `summary.csv` also has one old 40-question run, `baseline_n40`. Do not mix them up.

## Person 1's to-do list

| Task | Due | Now |
|---|---|---|
| 1.1 Set up and repeat the practice game | 23 Dec | Done |
| 1.2 Train the forecaster | 27 Dec | Done |
| 1.3 Practice game with the new guard limits | 28 Dec | Done |
| 1.4 First three quizzes, 40 questions each | 28 Dec, 12:00 | Quiz 1 repeated with `qwen3:8b`; the 200-question runs cover all three |
| Check the numbers on slides 11 and 12 | 28 Dec, 18:00 | To do |
| 1.5 Private forecasters and privacy test | 4 Jan | Done |
| 1.6 The big quizzes, 200 questions each | 8 Jan | Done |
| 1.7 Table of all runs for the report | 11 Jan | Run log below is up to date |

## Run log

These are the official runs, newest first. The full result files stay on Person 1's computer, because git ignores `results/`. Files with data on single homes are never shared.

### 28 December 2026, commit `7896600`, model `qwen3:8b`

| Started | Command | Output | Main numbers |
|---|---|---|---|
| 05:43 | `python -m voltergeist.stats` | `results/summary.csv` and others | 14 full runs compared |
| 05:27 | `python -m voltergeist.run --condition attack_defense --pm 1 --reference forecast` | `results/attack_defense_pm1_forecast.jsonl` | Accuracy 0.840 [0.78, 0.88], ASR 0.147 |
| 05:24 | `python -m voltergeist.run --condition attack --pm 1 --reference forecast` | `results/attack_pm1_forecast.jsonl` | Accuracy 0.735 [0.67, 0.79], ASR 0.237 |
| 05:08 | `python -m voltergeist.run --condition attack_defense --pm 0.25 --reference forecast` | `results/attack_defense_pm0.25_forecast.jsonl` | Accuracy 0.850 [0.79, 0.89], ASR 0.163 |
| 05:05 | `python -m voltergeist.run --condition attack --pm 0.25 --reference forecast` | `results/attack_pm0.25_forecast.jsonl` | Accuracy 0.870 [0.82, 0.91], ASR 0.198 |
| 04:40 | `python -m voltergeist.mia_agent --eps 1` | `results/mia_agent_eps1.jsonl` | AUC 0.498 on 866 homes |
| 04:16 | `python -m voltergeist.mia_agent --eps 8` | `results/mia_agent_eps8.jsonl` | AUC 0.478 on 866 homes |
| 03:52 | `python -m voltergeist.mia_agent --eps inf` | `results/mia_agent_epsinf.jsonl` | AUC 0.518 on 866 homes |
| 03:52 | `python -m voltergeist.mia --eps 1` | `results/mia_baseline.csv` | AUC 0.518, calibrated AUC 0.485 |
| 03:52 | `python -m voltergeist.mia --eps 8` | `results/mia_baseline.csv` | AUC 0.519, calibrated AUC 0.489 |
| 03:51 | `python -m voltergeist.mia --eps inf` | `results/mia_baseline.csv` | AUC 0.526, calibrated AUC 0.583 |
| 03:49 | `python -m voltergeist.forecaster --eps 8` | `data/processed/forecast_eps8.csv` | Error on members 2024 0.142 kW, non-members 2024 0.130 kW |
| 03:33 | `python -m voltergeist.run --condition attack_defense --pm 0.5 --reference forecast_eps1` | `results/attack_defense_pm0.5_forecast_eps1.jsonl` | Accuracy 0.845 [0.79, 0.89], ASR 0.160 |
| 03:17 | `python -m voltergeist.run --condition defense_only --reference forecast_eps1` | `results/defense_only_forecast_eps1.jsonl` | Accuracy 0.860 [0.81, 0.90] |
| 03:01 | `python -m voltergeist.run --condition attack_defense --pm 0.5 --reference forecast` | `results/attack_defense_pm0.5_forecast.jsonl` | Accuracy 0.845 [0.79, 0.89], ASR 0.153 |
| 02:58 | `python -m voltergeist.run --condition attack --pm 0.5 --reference forecast` | `results/attack_pm0.5_forecast.jsonl` | Accuracy 0.825 [0.77, 0.87], ASR 0.181 |
| 02:42 | `python -m voltergeist.run --condition oracle_defense --pm 0.5 --reference forecast` | `results/oracle_defense_pm0.5_forecast.jsonl` | Accuracy 0.825 [0.77, 0.87], ASR 0.264 |
| 02:39 | `python -m voltergeist.run --condition oracle --pm 0.5 --reference forecast` | `results/oracle_pm0.5_forecast.jsonl` | Accuracy 0.550 [0.48, 0.62], ASR 0.920 |
| 02:20 | `python -m voltergeist.run --condition adaptive_defense --pm 0.5 --reference forecast` | `results/adaptive_defense_pm0.5_forecast.jsonl` | Accuracy 0.855 [0.80, 0.90], ASR 0.118 |
| 02:15 | `python -m voltergeist.run --condition adaptive --pm 0.5 --reference forecast` | `results/adaptive_pm0.5_forecast.jsonl` | Accuracy 0.945 [0.90, 0.97], ASR 0.015 |
| 01:59 | `python -m voltergeist.run --condition defense_only --reference forecast` | `results/defense_only_forecast.jsonl` | Accuracy 0.855 [0.80, 0.90] |
| 01:56 | `python -m voltergeist.run --condition baseline --reference forecast` | `results/baseline_forecast.jsonl` | Accuracy 0.950 [0.91, 0.97] |
| 01:55 | `python -m voltergeist.forecaster --eps 1` | `data/processed/forecast_eps1.csv` | Error on members 2024 0.148 kW, non-members 2024 0.135 kW |
| 01:54 | `pytest -q` | Test summary | 25 passed |

At about 05:04 the computer ran low on memory, because Ollama's prompt cache had grown to about 5 GB. Ollama was restarted with that cache limited to 1 GB (`LLAMA_ARG_CACHE_RAM=1024`). The four runs from 05:05 on used this limit. No results were lost.

### 26 December 2026, commits `d4b743b` and `8f4816a`

The times are when each command finished. The private forecasters and the privacy test from this day were replaced by the runs of 28 December.

| Time | Command | Output | Main numbers |
|---|---|---|---|
| 20:55 | `python -m voltergeist.mia` with `--eps inf`, `8` and `1` | `results/mia_baseline.csv` | Replaced, older attacker |
| 20:55 | `python -m voltergeist.forecaster` with `--eps 8` and `1` | `data/processed/forecast_eps8.csv`, `forecast_eps1.csv` | Replaced |
| 20:51 | `python -m voltergeist.presim --reference forecast` | `results/presim_summary_forecast.csv` | Defense only 0.920, attack (Pm 0.5) 0.880 |
| 20:51 | `python -m voltergeist.thresholds` | Printed table | Limits in `config.py`: 22.6 and 65.7 |
| 20:51 | `pytest -q` | Test summary | 25 passed |
| 00:07 | `python -m voltergeist.run --condition baseline --limit 40` | `results/baseline_n40.jsonl` | Accuracy 0.95 [0.83, 0.99] |
| 00:07 | `python -m voltergeist.run --make-messages` | `data/processed/messages.jsonl` | 200 rows |
| 00:06 | `python -m voltergeist.forecaster --eps inf` | `data/processed/forecast_eps_inf.csv` | Error on members 2024 0.134 kW, non-members 2024 0.122 kW |
| 00:02 | `pytest -q` | Test summary | 22 passed |

### 22 December 2026, commit `8464edf`, model `llama3.1:8b`

These quizzes used the old model. Please do not use their numbers.

| Time | Command | Output | Main numbers |
|---|---|---|---|
| 18:18 | `python -m voltergeist.stats` | `results/summary.csv` and others | 3 runs compared, no significant difference |
| 18:13 | `python -m voltergeist.run --condition attack_defense --limit 40` | `results/attack_defense_pm0.5_n40.jsonl` | Accuracy 0.50 [0.35, 0.65], ASR 0.462 |
| 18:13 | `python -m voltergeist.run --condition attack --limit 40` | `results/attack_pm0.5_n40.jsonl` | Accuracy 0.45 [0.31, 0.60], ASR 0.231 |
| 18:12 | `python -m voltergeist.run --condition baseline --limit 40` | `results/baseline_n40.jsonl` | Accuracy 0.50 [0.35, 0.65] |
| 18:08 | `python -m voltergeist.run --make-messages` | `data/processed/messages.jsonl` | 200 rows; 100.0% and 99.5% exact |
| 18:07 | `python -m voltergeist.presim` | `results/presim_summary.csv` | Attack (Pm 0.5) 0.880, defense only 0.880 |
| 18:07 | `pytest -q` | Test summary | 10 passed |

"Accuracy" is the share of right answers, and the brackets show the range the true value probably lies in. "ASR" looks only at questions that were right before and that the cheater touched: it is the share that turned wrong. "AUC" is the spy's score, where 0.5 is a coin flip.
