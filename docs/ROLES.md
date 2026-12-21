# Who owns what

Each person decides within their own scope. A change that touches someone else's part goes to that owner first, and if two owners still disagree after a day, Caesar decides.

| Person | Owns and decides | Does not do |
|---|---|---|
| Person 2 | `forecaster.py` and `mia.py`, the three forecaster models, the membership inference baseline, the `INSPECTOR_THRESHOLDS` values in `config.py`, slides 8 to 10, the report sections on the forecaster and privacy | Run the official training jobs (Person 1 does), edit agent, attack or defense code |
| Person 3 | The deck file with its look and timing, the energy review of the simulation choices, slides 1 to 4 and 14, the reference list, the report introduction, background and data sections | Edit code, or edit other people's slides (comments only) |
| Person 1 | Every official run, the run log, the number check on slides 11 and 12, the run log appendix | Change code, settings or commands; an error goes to the group chat with its last 20 lines |
| Caesar | Agents, runner, attacks, defenses, the decision rule, `stats.py`, the rest of `config.py`, merging pull requests, slides 5 to 7 and 11 to 13, the report's system design, experiments, results, abstract and conclusion, final assembly | Edit other people's slides or report sections (comments only), or put his own test runs on slides or in the report |

## Shared work

Each shared piece has one lead.

- Inspector thresholds (tasks 2.2 and 3.4). Person 2 sets them; Person 3 checks them by season and raises any problem with Person 2.
- Simulation choices (battery size, price level, solar rule). Person 3 reviews and recommends; Caesar makes any code change.
- Slide 12. Caesar builds it, and its numbers come only from Person 1's run log.
- Related work. Person 2 writes the privacy part; Caesar writes the part on attacks against agents.
- Experiments and results. Caesar leads; Person 2 writes the membership inference part.
- Discussion and limitations. Caesar leads; Person 3 writes the energy limitations.

## Files in this repository

| Path | Owner |
|---|---|
| `src/voltergeist/forecaster.py`, `src/voltergeist/mia.py` | Person 2 |
| `INSPECTOR_THRESHOLDS` in `src/voltergeist/config.py` | Person 2 |
| Every other file in `src/`, `scripts/` and `tests/` | Caesar |
| `docs/RUNBOOK.md` | Caesar writes it, Person 1 follows it |
| `results/` (not committed) | Person 1 produces the official files |

## Rules for code

- Every change goes in through a pull request. Caesar reviews and merges.
- Edit only files you own. If you need a change in someone else's file, ask the owner in the group chat or open an issue.
- Official numbers on slides and in the report come only from runs in Person 1's run log.
