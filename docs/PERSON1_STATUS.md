# Where Person 1's work stands, explained simply

22 December 2026 · Person 1 runs the experiments and writes down what happened.

## The short version

We built the test track and drove the first three laps. The track works. The driver does not drive well yet, and some car parts have not arrived. To continue, we need **a better driver (Caesar)** and **the missing parts (Person 2)**.

## What the project does

Picture 30 houses with solar panels sharing one big battery. Every hour, a team of AI helpers picks one move:

- **CHARGE**: fill the battery.
- **DISCHARGE**: use the battery.
- **GRID**: leave the battery alone.

A simple rule tells us the right answer, so we can grade the helpers like a quiz. Then a cheater changes the helpers' notes, and we see how many answers go wrong. Last, guards try to catch the cheater.

## What we did

| What | In simple words | Result |
|---|---|---|
| Set up the project | Put everything on the computer that runs the tests | Works; all 10 automatic checks pass |
| Practice game without AI | Played the game with plain code first | Same numbers as the design document |
| Wrote the helpers' notes | Two AI helpers copied the meter and price readings for 200 hours | 100% and 99.5% copied exactly |
| Quiz 1: no cheater | 40 questions | 50% right |
| Quiz 2: with a cheater | The same 40 questions | 45% right |
| Quiz 3: cheater and guards | The same 40 questions | 50% right |

## What we found

**The AI is not good enough at the quiz yet.** We wanted at least 90% right without a cheater, and we got 50%. Someone who says "GRID" every time also gets 50%.

This matters because you cannot see whether a cheater hurts a student who is already guessing. So these three quizzes **do not yet show** whether the attack or the defense works.

Two things go wrong:

- **The decision maker charges too often.** It said CHARGE 25 times, and only 9 of those were right.
- **The guard shouts "cheater!" too often.** It flagged 36 of 44 honest notes.

It is not bad luck. We repeated quiz 1 and got the same 40 answers.

## What we need to continue

### From Caesar: pick the AI model (due 26 December)

We also tried another model, `qwen3:8b`. This was only practice, so **please do not put these numbers on slides or in the report**.

| Model | No cheater | With a cheater | Time per answer |
|---|---|---|---|
| `llama3.1:8b` (used now) | 50% | 45% | 0.6 seconds |
| `qwen3:8b`, thinking on (practice only) | 100% | 87.5% | 6.9 seconds |
| `qwen3:8b`, thinking off (practice only) | 85% | not tested | 0.7 seconds |

With thinking on, `qwen3:8b` is much better but about 11 times slower, because it "thinks out loud" before it answers. The code asks it not to (`/no_think`), but on our computer it still does. We turned thinking off with a separate test script: it was fast again, but got 85%, just under the 90% we want. Please decide:

1. Which model do we use?
2. If it is `qwen3:8b`, is thinking allowed? The plan says thinking off.
3. For slide 12, do we run the 40 questions with or without `--reference forecast`? The plan and the runbook say different things.

**Be careful when switching models.** The result files do not have the model in their name. If the old files stay in `results/`, the program thinks the quiz is already done and keeps the old answers. Person 1 will move the old files away first.

### From Person 2: the forecaster (due 27 December)

The forecaster guesses how much power the houses will use tomorrow. The guards compare the notes with that guess, so they need it to do their job well.

`forecaster.py` and `mia.py` are still empty boxes. The commands start and stop without an error, but they do nothing. We need:

1. The forecaster, started with `python -m voltergeist.forecaster --eps inf` (task 2.1).
2. New guard limits in `config.py` (task 2.2, due 28 December).
3. The two private versions, `--eps 8` and `--eps 1` (task 2.3, due 3 January).
4. The privacy test, `python -m voltergeist.mia` (task 2.4, due 6 January). **These dates clash:** Person 1 has to run it by 4 January (task 1.5).

### From Person 3

Nothing right now.

## Person 1's to-do list

| Task | Due | Now |
|---|---|---|
| 1.1 Set up and repeat the practice game | 23 Dec | Done |
| 1.2 Train the forecaster | 27 Dec | Waiting for Person 2 |
| 1.3 Practice game with the new guard limits | 28 Dec | Waiting for Person 2 |
| 1.4 First three quizzes, 40 questions each | 28 Dec, 12:00 | Done once; will repeat when the model is chosen |
| Check the numbers on slides 11 and 12 | 28 Dec, 18:00 | Waiting for the slides |
| 1.5 Private forecasters and privacy test | 4 Jan | Waiting for Person 2 |
| 1.6 The big quizzes, 200 questions each | 8 Jan | Waiting for the model and the forecaster |
| 1.7 Table of all runs for the report | 11 Jan | Started, see below |

**What happens next:** Caesar picks the model, and we repeat the three quizzes. Person 2 delivers the forecaster, and we train it and repeat the tests with it. After that we start the big quizzes.

## Run log

These are the official runs, newest first. All of them used commit `8464edf` on 22 December 2026. The result files stay on Person 1's computer, because git ignores `results/`.

| Time | Command | Output | Main numbers |
|---|---|---|---|
| 18:18 | `python -m voltergeist.stats` | `results/summary.csv` and others | 3 runs compared, no significant difference |
| 18:13 | `python -m voltergeist.run --condition attack_defense --limit 40` | `results/attack_defense_pm0.5_n40.jsonl` | Accuracy 0.50 [0.35, 0.65], ASR 0.462 |
| 18:13 | `python -m voltergeist.run --condition attack --limit 40` | `results/attack_pm0.5_n40.jsonl` | Accuracy 0.45 [0.31, 0.60], ASR 0.231 |
| 18:12 | `python -m voltergeist.run --condition baseline --limit 40` | `results/baseline_n40.jsonl` | Accuracy 0.50 [0.35, 0.65] |
| 18:08 | `python -m voltergeist.run --make-messages` | `data/processed/messages.jsonl` | 200 rows; 100.0% and 99.5% exact |
| 18:07 | `python -m voltergeist.presim` | `results/presim_summary.csv` | Attack (Pm 0.5) 0.880, defense only 0.880 |
| 18:07 | `pytest -q` | Test summary | 10 passed |

"Accuracy" is the share of right answers, and the brackets show the range the true value probably lies in. "ASR" looks only at questions that were right before and that the cheater touched: it is the share that turned wrong.
