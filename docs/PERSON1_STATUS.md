# Where Person 1's work stands, explained simply

29 December 2026 · Person 1 runs the experiments and writes down what happened.

## The short version

**All runs are finished, and no new ones are planned.** The new AI model is good at the quiz, the cheater can hurt it, and the guards help a lot against the strongest cheater. A new, smarter spy can find out whose data we used when there is no privacy protection. With privacy protection it finds far fewer homes. The result tables are in [docs/results](results/).

## What the project does

Picture 30 houses with solar panels sharing one big battery. Every hour, a team of AI helpers picks one move:

- **CHARGE**: fill the battery.
- **DISCHARGE**: use the battery.
- **GRID**: leave the battery alone.

A simple rule tells us the right answer, so we can grade the helpers like a quiz. Then a cheater changes the helpers' notes, and we see how many answers go wrong. Last, guards try to catch the cheater.

## What we found

Every quiz has the same 200 questions. The table shows how many answers were right. "Pm" is how often the cheater tries to change a note.

One of the guards, the Inspector, checks the notes. We tried two versions: an AI Inspector, and a coded Inspector that only follows fixed limits. The coded one was tested in four of the six cases.

| Who is cheating? | No guards | Guards with AI Inspector | Guards with coded Inspector |
|---|---|---|---|
| Nobody | 95.0% | 85.5% | 91.0% |
| Random cheater, pm 0.25 | 87.0% | 85.0% | not run |
| Random cheater, pm 0.5 | 82.5% | 84.5% | 89.0% |
| Random cheater, pm 1 | 73.5% | 84.0% | not run |
| AI cheater, pm 0.5 | 94.5% | 85.5% | 91.0% |
| Perfect cheater (oracle), pm 0.5 | 55.0% | 82.5% | 68.5% |

- **The AI helpers are good now.** `qwen3:8b` gets 95% right without a cheater. Our target was 90%.
- **We can only be sure that the guards help against the perfect cheater.** This is true for both Inspectors. Against the random cheater the guards also look useful at pm 1 (AI Inspector, corrected p = 0.095) and at pm 0.5 (coded Inspector, corrected p = 0.37), but these results do not pass our test.
- **The AI Inspector stops too many honest notes.** When nobody cheats, it raises 229 false alarms and makes the score 9.5 points worse. The coded Inspector raises 14, and its loss of 4 points is too small to be sure about (corrected p = 0.92).
- **The coded Inspector misses the perfect cheater.** It catches only 3% of the notes that cheater changed, and the AI Inspector catches 84%. So neither Inspector is best everywhere.
- **The AI cheater is weak.** It lowers the score by only half a point.
- **The private forecaster did not visibly weaken the guards.** We found no significant difference between `eps 1` and no privacy. We tested this with the AI Inspector only.

### Can someone find out whose data we used?

We trained the forecaster on data from some homes. A spy then tries to guess which homes those were. We tried three kinds of spy. The new one, the shadow model spy, first trains its own copies of the forecaster to learn what a home from the training data looks like.

**How many of the training homes does each spy find?** Here a spy may wrongly accuse only 1 in 100 of the other homes. Pure guessing would find 1%.

| Privacy level | AI spy | Best simple spy | New shadow model spy |
|---|---|---|---|
| None (`eps inf`) | 0% | 3% | **44%** |
| Medium (`eps 8`) | 0% | 1% | **9%** |
| Strong (`eps 1`) | 0% | 2% | **2-3%** |

**How good is each spy overall?** A score of 0.5 is the same as flipping a coin, and 1.0 is always right.

| Privacy level | AI spy | Best simple spy | New shadow model spy |
|---|---|---|---|
| None (`eps inf`) | 0.52 | 0.58 | 0.90 |
| Medium (`eps 8`) | 0.48 | 0.52 | 0.66-0.68 |
| Strong (`eps 1`) | 0.50 | 0.52 | 0.60-0.61 |

- **Without privacy protection, the forecaster gives away whose data we used.** The AI spy and the simple spies are close to coin flipping, but the new spy finds 44% of the training homes.
- **Privacy protection works.** The new spy finds 9% at `eps 8` and 2-3% at `eps 1`. The overall score at `eps 1` is still a little above a coin flip, so the leak is small but not zero.
- **We checked the new spy.** The same attack on a model that never saw these homes stays close to coin flipping (0.46 to 0.49), as it should.

All spies were tested on the same 866 homes without solar panels. We ran the new spy with two sets of practice homes. The 44% and 9% come from the `auxiliary` set. The `candidates` set gives 35% and 9%. At `eps 1` the two sets give 3.3% and 1.7%. "Best simple spy" is the higher score of the main and calibrated attacks in `mia_baseline.csv`. The new spy is in `mia_shadow.csv`.

## What we need to continue

- **Caesar:** send the slides. Person 1 will check every number against the files in `docs/results`.
- **Report and slides:** please use only the 200-question numbers. `summary.csv` also has one old 40-question run, `baseline_n40`. Do not use that row.
- **Report and slides:** `comparisons.csv` now has 27 comparisons, not 20, so the corrected p values of the older runs changed too. Please copy them from the current file.

## Person 1's to-do list

| Task | Due | Now |
|---|---|---|
| 1.1 Set up and repeat the practice game | 23 Dec | Done |
| 1.2 Train the forecaster | 27 Dec | Done |
| 1.3 Practice game with the new guard limits | 28 Dec | Done |
| 1.4 First three quizzes, 40 questions each | 28 Dec, 12:00 | Quiz 1 repeated with `qwen3:8b`; the 200-question runs cover all three |
| Check the slide numbers against `docs/results` | 30 Dec | Waiting for the slides |
| 1.5 Private forecasters and privacy test | 4 Jan | Done |
| 1.6 The big quizzes, 200 questions each | 8 Jan | Done, with four extra quizzes for the coded Inspector |
| Shadow model privacy test | Extra | Done |
| 1.7 Table of all runs for the report | 11 Jan | Run log and computer details below are up to date |

## The computer

All official runs were made on this one laptop. The details were read from the machine on 29 December 2026.

| Part | Details |
|---|---|
| Graphics card | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB memory (8188 MiB), driver 610.91 |
| Processor | Intel Core i5-13500HX (13th Gen), 14 cores, 20 threads |
| RAM | 16 GB (2 × 8 GB, 4800 MT/s); 6.6 GiB of it is available to WSL 2 |
| Windows | Windows 11 Home 26H2, 64-bit, build 26300.10251 |
| Linux | Ubuntu 26.04 LTS in WSL 2; all runs were made here |
| Ollama | 0.40.25, the Linux version inside WSL 2 |
| Model | `qwen3:8b`, 8.2B parameters, Q4_K_M quantization, thinking off, fully on the graphics card |
| Speed | 41.5 tokens per second in `baseline_forecast` |
| Python | 3.12.16, PyTorch 2.16.0 with CUDA 13.2 |

## Run log

These are the official runs, newest first. The full result files stay on Person 1's computer, because git ignores `results/`. Files with data on single homes are never shared.

### 28 December 2026, afternoon, commit `bd2784c`, model `qwen3:8b`

The times are when each command finished. The shadow model runs do not use the language model, and some of them ran at the same time.

| Finished | Command | Output | Main numbers |
|---|---|---|---|
| 17:26 | `python -m voltergeist.mia_shadow --eps 1 --pool candidates` | `results/mia_shadow.csv` | Finds 1.7% [0.8, 3.4], AUC 0.606, control AUC 0.488 |
| 17:21 | `python -m voltergeist.mia_shadow --eps 1 --pool auxiliary` | `results/mia_shadow.csv` | Finds 3.3% [2.0, 5.5], AUC 0.597, control AUC 0.493 |
| 17:20 | `python -m voltergeist.mia_shadow --eps 8 --pool candidates` | `results/mia_shadow.csv` | Finds 8.8% [6.4, 11.9], AUC 0.679, control AUC 0.463 |
| 17:13 | `python -m voltergeist.mia_shadow --eps inf --pool candidates` | `results/mia_shadow.csv` | Finds 34.9% [30.5, 39.6], AUC 0.904, control AUC 0.468 |
| 17:13 | `python -m voltergeist.mia_shadow --eps 8 --pool auxiliary` | `results/mia_shadow.csv` | Finds 9.3% [6.9, 12.4], AUC 0.665, control AUC 0.476 |
| 17:08 | `python -m voltergeist.mia_shadow --eps inf --pool auxiliary` | `results/mia_shadow.csv` | Finds 44.2% [39.5, 49.0], AUC 0.896, control AUC 0.478 |
| 17:04 | `python -m voltergeist.stats` | `results/summary.csv` and others | 18 full runs, 27 comparisons |
| 17:04 | `python -m voltergeist.run --condition oracle_defense --pm 0.5 --reference forecast --inspector threshold` | `results/oracle_defense_pm0.5_forecast_ins-threshold.jsonl` | Accuracy 0.685 [0.62, 0.75], ASR 0.609 |
| 16:55 | `python -m voltergeist.run --condition adaptive_defense --pm 0.5 --reference forecast --inspector threshold` | `results/adaptive_defense_pm0.5_forecast_ins-threshold.jsonl` | Accuracy 0.910 [0.86, 0.94], ASR 0.103 |
| 16:45 | `python -m voltergeist.run --condition attack_defense --pm 0.5 --reference forecast --inspector threshold` | `results/attack_defense_pm0.5_forecast_ins-threshold.jsonl` | Accuracy 0.890 [0.84, 0.93], ASR 0.111 |
| 16:37 | `python -m voltergeist.run --condition defense_only --reference forecast --inspector threshold` | `results/defense_only_forecast_ins-threshold.jsonl` | Accuracy 0.910 [0.86, 0.94] |

"Finds" is the share of training homes found when 1 in 100 other homes is wrongly accused (TPR at 1% FPR). Ollama ran with its prompt cache limited to 1 GB.

### 28 December 2026, night, commit `7896600`, model `qwen3:8b`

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
