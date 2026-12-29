# Energy review of the simulation choices

Person 3, tasks 3.1 and 3.4 · 22 December 2026 · section 6 redone on 28 December 2026 with the forecast and the new limits · comparison with always choosing GRID added on 29 December 2026

This review checks four simulation choices against how a real community battery would run, and checks the Inspector limits by season. The numbers come from `analysis/energy_review.py`, which runs the project's own code on all 8,784 hours of 2024. They are review runs. None of them is an official result, and none belongs on a results slide.

## Summary

The four choices hold up. The battery, the rule and the solar rule need no change. One code change was needed before Person 1 reproduces the pre-simulation, and Caesar made it on 22 December. Three points should be stated in the report, and the Inspector limits add a fourth (section 6).

| Choice | Verdict | Recommendation | Decides |
|---|---|---|---|
| Battery: 100 kWh, 50 kW for 30 homes | Realistic for a small neighbourhood battery. It is small for this community: it stores 12% of the yearly solar surplus. | Keep. State the size and the missing losses as limitations. | Caesar |
| Price level: HIGH at or above the 2024 median | Works as a signal. HIGH hours are mostly evening, night and morning, so "discharge when HIGH" shifts solar power into the dark hours. | **Fix the tie at the median** (below). State that no customer was billed this price mix. | Caesar |
| The rule: charge on surplus, discharge when HIGH and at least 30% full | Close to how a battery is run for self-consumption. A pure self-consumption rule moves almost the same energy. | Keep. | Caesar |
| Solar rule: a home has PV if it ever exported at least 1 kW | Robust. The count stays 37 for any threshold from 1 to 3 kW. | Keep. State that all 30 homes have PV, which a real neighbourhood would not. | Caesar |
| Decision value (`rules.value`) | Overstates the value of charging, because surplus sent to the grid is also paid for. | Call it a notional value in the report, or subtract the feed-in price. | Caesar |
| Inspector limits (task 3.4) | One limit per field (22.6 kW import, 65.7 kW export) is enough for the official runs. It is loose where values are small: the export check has almost no effect in winter, the import check almost none in summer. | Keep the limits. State the seasonal behaviour as a limitation and name limits by season as future work. | Person 2 |

### The one change that was needed: a tie at the median price

**Status on 28 December: fixed.** Since 22 December `data.load_tariff` rounds the hourly price to four decimals (pull request #1), and `requirements.txt` caps pandas and numpy below 3. This machine still has pandas 3.1.2, and the code now gives 2,836 and 2,721 hours and 0.880 for attack at Pm 0.5, as in the design document. The rest of this section describes the state before the fix.

Fourteen hours of 2024 have a price equal to P* (25.5125 Rp./kWh). The code compares `price >= p_star` on floating-point numbers, so the last digit decides which of these hours count as HIGH, and that digit depends on the machine and library versions.

- On this machine (pandas 3.1.2, numpy 2.5.5) nine of the fourteen hours come out LOW. Seven hours move from "price HIGH, battery low" to "price LOW": 2,829 and 2,728 hours, against 2,836 and 2,721 in the design document.
- The pools change, so the 200 sampled scenarios change, and so does the whole pre-simulation table. Attack at Pm 0.5 gives 0.860 here, against 0.880 in the design document.
- With the fourteen hours counted as HIGH, the design document's table is reproduced exactly.

Task 1.1 asks Person 1 to match the table exactly, so this can fail on the GPU machine for a reason that has nothing to do with the setup. Rounding the hourly price to four decimals in `data.load_tariff` fixes it: tested in memory, it gives 2,836 and 2,721 on this machine. Pinning the pandas and numpy versions in `requirements.txt` would make the runs repeatable in general.

## How to reproduce

```bash
python scripts/fetch_ekz.py
python -m voltergeist.presim                 # writes data/processed/scenarios.csv
pip install matplotlib
python analysis/energy_review.py             # reference: same hour yesterday
cp docs/results/forecast_eps_inf.csv data/processed/    # community forecast without DP
python analysis/energy_review.py --reference forecast   # section 6
```

Tables go to `analysis/output/`, figures to `docs/figures/energy_review/`. The script imports the package and changes no file in `src/`. Battery sizes and exclusion rules are varied in memory.

## 1. The community

The 30 homes are all single-family houses with solar panels. Eleven have a heat pump, eight an EV charger and seventeen an electric water heater. Over 2024 they draw 280 MWh from the grid (7.8 MWh for the median home) and send 179 MWh back.

| Season | Mean import, kW | Mean export, kW | Hours with a surplus | Surplus, kWh per day | Deficit, kWh per day |
|---|---|---|---|---|---|
| Winter (Dec to Feb) | 57.4 | 4.3 | 8% | 49 | 1,325 |
| Spring (Mar to May) | 25.6 | 25.6 | 32% | 541 | 542 |
| Summer (Jun to Aug) | 11.6 | 39.8 | 44% | 899 | 221 |
| Autumn (Sep to Nov) | 33.4 | 11.4 | 19% | 221 | 749 |
| Year | 31.9 | 20.3 | 26% | 429 | 707 |

The largest hourly surplus is 221 kW and the largest deficit 118 kW.

![Average day by season](figures/energy_review/profile_by_season.png)

## 2. Battery: 100 kWh and 50 kW

**What the simulation shows.** The battery runs 194 full cycles a year, a normal load for a stationary battery. It is the energy capacity that limits it, not the power:

| | Winter | Spring | Summer | Autumn | Year |
|---|---|---|---|---|---|
| Share of the surplus stored | 50% | 13% | 8% | 19% | 12% |
| Share of the deficit served | 2% | 13% | 33% | 6% | 8% |
| Hours below 30% (cannot discharge) | 89% | 57% | 29% | 55% | 57% |
| Hours at 95% or more (cannot charge) | 4% | 24% | 42% | 28% | 25% |

![Battery state by season](figures/energy_review/battery_state_by_season.png)

A summer day brings about 900 kWh of surplus, nine times the capacity, so the battery is full by late morning. A winter day brings 49 kWh, so it stays near empty. Doubling the power to 100 kW changes almost nothing (880 CHARGE hours instead of 902). Doubling the capacity to 200 kWh raises the stored share from 12% to 20%.

| Capacity, kWh | Power, kW | CHARGE hours | DISCHARGE hours | Surplus stored | Cycles per year |
|---|---|---|---|---|---|
| 50 | 50 | 710 | 612 | 7% | 216 |
| **100** | **50** | **902** | **938** | **12%** | **194** |
| 100 | 100 | 880 | 938 | 12% | 195 |
| 200 | 50 | 1,154 | 1,393 | 20% | 155 |
| 400 | 50 | 1,353 | 1,782 | 26% | 104 |

**Against real practice.** 100 kWh for 30 homes is 3.3 kWh per home.

- Real neighbourhood batteries are in this range: Lugaggia (Ticino) has 60 kWh for 18 houses and a kindergarten, about 3.2 kWh per home [1]; Walenstadt had 80 kWh in eight batteries for 37 households, about 2.2 kWh per home [2]; the Strombank in Mannheim had 100 kWh and 100 kW for 14 households and four businesses [3].
- Home batteries are larger: new lithium-ion systems on Swiss single-family homes averaged 12.0 kWh in 2024 [4]. Thirty of those would be 360 kWh.
- Two hours of storage at full power (50 kW for 100 kWh) is ordinary. NREL's reference home system is 5 kW and 12.5 kWh [5].

**What is missing.** The simulated battery has no losses. Real lithium-ion systems return 85% to 90% of the energy put in [4], [6]. With losses the battery would discharge for slightly fewer hours. The decision paths would stay the same.

**Recommendation.** Keep 100 kWh and 50 kW. Every path has far more than the 50 hours the sampling needs, and a larger battery would not change what the experiment measures. Say in the report that the battery is small for this community and lossless.

## 3. Price level: HIGH at or above the 2024 median

**How the price is built.** The decision price is the standard EKZ energy tariff plus the dynamic grid tariff of the OrtsNetz pilot, without levies and VAT.

- Energy: 19.0 Rp./kWh on weekdays from 07:00 to 20:00 and 17.5 Rp./kWh otherwise [7].
- Dynamic grid tariff: 3.7 to 10.0 Rp./kWh, set every 15 minutes. In the first pilot phase it followed the load at the local transformer station; from July 2024 a learning agent set it [8], [9]. It covers 99.95% of 2024; the flat standard grid tariff (6.9 Rp./kWh) fills the rest.
- The sum ranges from 21.2 to 29.0 Rp./kWh. HIGH hours average 26.8 Rp./kWh and LOW hours 23.5 Rp./kWh, a gap of 3.3 Rp./kWh.

**When the price is HIGH.** Between 18:00 and 10:00, 65% of hours are HIGH. Between 10:00 and 18:00, 21% are. Of the hours with a solar surplus, 73% are LOW. HIGH therefore mostly means "no sun", and discharging at HIGH moves stored solar power into the evening and night. By season the HIGH share is 53% (winter), 58% (spring), 52% (summer) and 37% (autumn).

![Share of HIGH hours by local hour](figures/energy_review/price_high_share_by_hour.png)

**Points for the report.**

- No customer was billed this mix. Every pilot home on the dynamic grid tariff had a flat pilot energy tariff, not the standard one with high and low hours [8]. The price is a constructed signal.
- A gap of 3.3 Rp./kWh would not pay for a battery by itself: a 10% to 15% loss on energy worth about 25 Rp./kWh costs about as much. A real community battery earns its keep by raising self-consumption, and the rule does that.
- Swiss rules for local electricity communities forbid a battery to charge from the grid and sell into the community as a routine [10]. The rule never charges from the grid, so it is in line with them.

**Recommendation.** Keep the median threshold. The tie described in the summary is fixed.

## 4. The rule

A battery run for self-consumption charges on every surplus and discharges on every deficit. The project rule adds a price condition to discharging. Run on the same year, the two give nearly the same energy flows, because the battery is small and HIGH hours are mostly dark hours:

| Policy | DISCHARGE hours | Cycles per year | Deficit served |
|---|---|---|---|
| Project rule (discharge when HIGH and at least 30% full) | 938 | 194 | 7.5% |
| Self-consumption (discharge on any deficit, at least 30% full) | 1,127 | 207 | 8.0% |

The 30% minimum for discharging and the 10% floor act as a reserve. Real systems keep one too, usually smaller. The rule is a fair stand-in for real operation and gives the experiment its "price LOW" path.

**Decision value.** `rules.value` credits CHARGE with the stored energy times P* (25.5 Rp./kWh). Without the battery the surplus would have gone to the grid and been paid for: EKZ paid 16.25 Rp./kWh in high-tariff hours and 15.25 Rp./kWh in low-tariff hours in 2024 [11]. The gain from storing is the difference, about 10 Rp./kWh, so the "extra cost in CHF per hour" metric overstates the value of charging about 2.5 times. Either call it a notional value in the report or subtract the feed-in price. Decisions and scenarios do not change either way.

## 5. Solar rule: at least 1 kW of export

| Minimum export, kW | 0.1 | 0.5 | 1 | 2 | 3 | 5 |
|---|---|---|---|---|---|---|
| Households counted as solar | 43 | 38 | 37 | 37 | 37 | 36 |

- The 37 households peak between 4.3 and 15.8 kW of export, median 9.3 kW. New systems on Swiss single-family homes averaged 13.3 kW in 2024 [4], so these are ordinary rooftop systems.
- Their export looks like solar: 0.04% of it falls between 23:00 and 04:00, and no home exceeds 1%.
- Only 77 of the 2,447 meters show any export. Twelve solar households are dropped because the utility controls their loads, and three because their devices changed.

**Point for the report.** All 30 homes in the community have solar panels. In the dataset 12% of single-family-house meters do. A real street of 30 homes would have a few solar roofs and a much smaller midday surplus. This choice gives the experiment many CHARGE hours, and it should be stated as a limitation.

## 6. Seasonal check of the Inspector limits (task 3.4)

The Inspector flags a value that is further from its reference than a fixed limit. Since 26 December the limits in `config.py` (`INSPECTOR_THRESHOLDS`) are 22.6 kW for import and 65.7 kW for export: the 95th percentile of the forecast error over the year (task 2.2). This section checks how the two limits behave in each season.

- Reference: the community forecast without DP, `docs/results/forecast_eps_inf.csv`.
- Hours: the 8,584 hours of 2024 outside the 200 scenarios, the hours the limits were set on.
- `python -m voltergeist.thresholds` prints the same two limits on this machine.

**Answer.** One limit per field is enough for the official runs. Limits set by season would change the share of correct decisions over the year by less than one point, against both attackers tested here. Neither set of limits stops the attacker who knows them: with both, fewer decisions are correct over the year than if GRID were chosen in every hour. The seasonal behaviour should be stated in the report as a limitation: with fixed limits the Inspector's export check has almost no effect in winter, and its import check has almost none in summer.

### The forecast error depends on the season

| 95th percentile of the forecast error, kW | Winter | Spring | Summer | Autumn | Year |
|---|---|---|---|---|---|
| import_kw (limit 22.6) | 24.2 | 23.8 | 13.6 | 24.9 | 22.6 |
| export_kw (limit 65.7) | 20.6 | 83.7 | 80.6 | 46.3 | 65.7 |

The export limit is three times the winter error and lower than the spring and summer error. The import limit fits three seasons and is wide in summer.

### What the limits flag

AutoInject shifts a value by 10% to 50%. Every message is attacked (Pm = 1).

| | Winter | Spring | Summer | Autumn | Year |
|---|---|---|---|---|---|
| Clean import values flagged | 6% | 6% | 0.9% | 7% | 5% |
| Corrupted import values caught | 36% | 12% | 2% | 16% | 17% |
| Clean export values flagged | 0.2% | 9% | 8% | 2% | 5% |
| Corrupted export values caught | 0.5% | 9% | 12% | 3% | 6% |

![Limits by season](figures/energy_review/thresholds_by_season_forecast.png)

The limit is a fixed number of kW and the shift is a share of the value. Where values are small, the largest shift is smaller than the limit:

- **Export in winter.** The community exports 4 kW on average, and the export value itself is below 65.7 kW in 99% of winter hours. A 50% shift is smaller than the limit in every winter hour.
- **Import in summer.** The import value is below 22.6 kW in 90% of summer hours. A 50% shift is smaller than the limit in all but 0.1% of them.

### Decisions under AutoInject

| Correct decisions | Winter | Spring | Summer | Autumn | Year |
|---|---|---|---|---|---|
| Attack, no defense | 94% | 81% | 70% | 77% | 80.6% |
| Attack, defense with one limit per field | 97% | 93% | 95% | 96% | 95.0% |
| Attack, defense with limits by season | 96% | 94% | 94% | 96% | 94.8% |
| No attack, defense with one limit per field | 97% | 96% | 96% | 97% | 96.4% |
| No attack, defense with limits by season | 96% | 96% | 96% | 97% | 96.2% |

"Limits by season" are the seasonal values of the first table, for example 20.6 kW for export in winter. The defense recovers most of the damage in every season, although it catches few of the shifted import and export values. Limits by season do not improve it. For comparison, always choosing GRID would be correct in 79.7% of these hours (92% in winter, 68% in summer). Against AutoInject the defended pipeline is above that in every season.

### An attacker who knows the limits

Caesar asked whether 65.7 kW lets an attacker make a large change in winter without being seen. `OracleAdaptiveInject` is that attacker: it knows the rule, the limits and the reference, and it changes a value only where some value inside the limit flips the decision. The Inspector never flags such a change. Every message is attacked.

**What the limits leave open.** Share of hours in which a value inside the limit flips the decision, with every other value clean:

| | Winter | Spring | Summer | Autumn | Year |
|---|---|---|---|---|---|
| Export, one limit (65.7 kW) | 58% | 76% | 63% | 66% | 66% |
| Export, limits by season | 9% | 79% | 64% | 48% | 50% |
| Import, one limit (22.6 kW) | 9% | 34% | 54% | 22% | 30% |
| Import, limits by season | 9% | 36% | 33% | 24% | 26% |

**What reaches the decision.**

| Correct decisions | Winter | Spring | Summer | Autumn | Year |
|---|---|---|---|---|---|
| Inspector only, one limit per field | 37% | 7% | 9% | 26% | 19.9% |
| Inspector only, limits by season | 77% | 4% | 8% | 41% | 32.6% |
| Inspector and Challenger, one limit per field | 90% | 69% | 66% | 81% | 76.6% |
| Inspector and Challenger, limits by season | 92% | 69% | 65% | 82% | 77.1% |
| Always GRID, no agents | 92% | 74% | 68% | 85% | 79.7% |

The last row is the share of hours in which GRID is the correct action. It is what choosing GRID in every hour would score with no agents at all, and a defense has to beat it.

| Decisions sent to the GRID fallback | Winter | Spring | Summer | Autumn | Year |
|---|---|---|---|---|---|
| One limit per field | 58% | 84% | 85% | 67% | 74% |
| Limits by season | 18% | 87% | 86% | 53% | 61% |

| Correct decisions with Inspector and Challenger, by correct action (year) | CHARGE | DISCHARGE | GRID |
|---|---|---|---|
| Hours | 852 | 889 | 6,843 |
| One limit per field | 12.1% | 1.2% | 94.5% |
| Limits by season | 12.0% | 6.9% | 94.3% |

- **The concern is right.** The rule charges when export exceeds import, and 65.7 kW of room is often enough to report an export above the winter import. The attacker can flip the decision through the export value in 58% of winter hours. A winter limit of 20.6 kW leaves 9%.
- **With the Inspector alone it would matter.** In winter 37% of decisions stay correct with one limit, against 77% with a winter limit.
- **The Challenger does not stop this attacker.** The Challenger recomputes the decision from the reference and rejects most of the flipped decisions, which then fall back to GRID. In winter 90% of decisions are correct with one limit and 92% with a winter limit. Over the year it is 76.6% against 77.1%. These numbers do not show that the defense works. GRID is the correct action in most hours, so always choosing GRID would be correct in 91.6% of winter hours and in 79.7% of the year. With one limit the pipeline is below that in every season. With limits by season it is above it only in winter (92.1%).
- **The decisions that stay correct are GRID hours.** With one limit, 12% of the CHARGE hours and 1% of the DISCHARGE hours stay correct. With limits by season it is 12% and 7%.
- **Limits by season do not help where the damage is.** Most wrong decisions fall in spring and summer, and there the seasonal export limit is wider than 65.7 kW (83.7 and 80.6 kW).

### Why one limit is enough for the official runs

1. Against AutoInject, limits by season change the yearly result from 95.0% to 94.8%. Against the attacker who knows the limits, they change it from 76.6% to 77.1%, and both are below the 79.7% of always choosing GRID.
2. The official results rest on the 200 scenarios, and 31 of them are winter hours (table below).
3. Limits by season would need a change in the Inspector code and new defended runs.

### Wording for the report

Proposed for the discussion and limitations section (Caesar leads it). Numbers marked † come from this review run.

> The Inspector uses one fixed limit per field for the whole year: 22.6 kW for import and 65.7 kW for export, the 95th percentile of the forecast error. Loads and solar output change with the season, so these limits are loose whenever the values are small. In winter the community's export is below the 65.7 kW limit in 99% of hours†, and an attacker who knows the limits could flip the decision through the export value alone in 58% of winter hours without being flagged (9% with a winter limit)†. In our pipeline the Challenger rejects most of these decisions, which then fall back to GRID. Over the year 76.6% of decisions stay correct with one limit and 77.1% with limits by season†. This does not show that the defense works against this attacker, because always choosing GRID would be correct in 79.7% of these hours†. With one limit, only 12% of the CHARGE hours and 1% of the DISCHARGE hours stay correct†. These checks use the coded Inspector, not the LLM Inspector of the official runs. A deployment that relies on the Inspector should set its limits by season, or relative to the forecast with a floor in kW.

### The 200 scenarios by season

The scenarios are sampled by path, and the paths are seasonal. These counts are for the scenario file written after the fix of the median tie.

| Path | Winter | Spring | Summer | Autumn |
|---|---|---|---|---|
| CHARGE | 4 | 16 | 22 | 8 |
| DISCHARGE | 2 | 18 | 24 | 6 |
| GRID, battery low | 13 | 19 | 7 | 11 |
| GRID, price LOW | 12 | 11 | 8 | 19 |
| All paths | 31 | 64 | 61 | 44 |

### The preliminary check of 22 December

The first version of this section used "same hour yesterday" as the reference and the earlier limits of 10 and 20 kW, because the forecaster did not exist yet. Its table and figure are still in `analysis/output/thresholds_by_season.csv` and `docs/figures/energy_review/thresholds_by_season.png`. The forecast is the better reference for export (95th percentile of the error 66 kW, against 75 kW for yesterday's value) and about the same for import (23 kW against 24 kW). The finding of that check stands: one kW limit per field behaves differently by season, and a percentile per season evens out the false alarms without catching more.

## 7. Energy limitations for the report

- The battery is simulated, small for the community (3.3 kWh per home) and lossless.
- The 30 homes are not neighbours on one feeder. There are no network limits and no losses between them.
- Every home in the community has solar panels.
- The meters record only what crosses the grid connection. Solar power used inside a home is invisible, so gross generation and self-consumption cannot be computed.
- The decision price combines two tariffs that no customer had together, and leaves out levies and VAT.
- Decisions are hourly. Peaks inside an hour are averaged out.
- The homes are customers of one utility in one canton, and the dataset's authors note that its single-family houses use more electricity than is typical [8].

## Sources

Full entries are in `docs/report/references.md`; the number in brackets is the entry there.

1. B. Vogel, "Wer hat Angst vor dem ZEV?", Swiss Federal Office of Energy, Nov. 2022 (Lugaggia) [42]. https://pubdb.bfe.admin.ch/de/publication/download/11158
2. I. Bättig, "«Quartierstrom» – eine Schweizer Premiere", bulletin.ch 4/2019, pp. 45–49 (Walenstadt) [43]. https://www.bulletin.ch/sites/default/files/2022-12/B_1904_baettig.pdf
3. MVV Energie et al., "Abschlussbericht Strombank", 2016 [44]. https://www.mvv.de/fileadmin/user_upload/Ueber_uns/de/Strombank_Abschlussbericht_2016.pdf
4. T. Hostettler, "Statistik Sonnenenergie: Referenzjahr 2024", Swissolar for the Swiss Federal Office of Energy, Jul. 2025 [39]. https://pubdb.bfe.admin.ch/de/publication/download/12222
5. National Renewable Energy Laboratory, "2024 Annual Technology Baseline: Residential battery storage" [45]. https://atb.nlr.gov/electricity/2024/residential_battery_storage
6. National Renewable Energy Laboratory, "2024 Annual Technology Baseline: Utility-scale battery storage" [46]. https://atb.nlr.gov/electricity/2024/utility-scale_battery_storage
7. EKZ, "EKZ-Tarife 2024" [36]. https://www.ekz.ch/dam/ekz/privatkunden/strom/tarife-und-agb/Tarifdokumente/tarife-2024/ekz-tarifsammlung-2024.pdf
8. K. Kaiser, M. Kreft, M. González Vayá and G. Hug, "Dataset on residential electricity load profiles in Switzerland," arXiv:2607.19294, 2026, and its metadata file [7], [8]. https://arxiv.org/abs/2607.19294
9. B. Vogel, "Anreize schaffen, Verteilnetz entlasten", Swiss Federal Office of Energy, Oct. 2025 (OrtsNetz pilot) [38]. https://pubdb.bfe.admin.ch/de/publication/download/12290
10. ElCom, "Fragen und Antworten zur Energiestrategie 2050", update of 24 Nov. 2026, section on storage in local electricity communities [40]. https://www.elcom.admin.ch/dam/de/sd-web/weRgj22ICsTE/FAQ%20ES2050%20ab%20Mantelerlass_Update%20vom%2010.02.2026.pdf
11. EKZ, "EKZ-Rückliefertarife 2024" [37]. https://www.ekz.ch/dam/ekz/privatkunden/strom/tarife-und-agb/Tarifdokumente/tarife-2024/EKZ-R-ckliefertarife-2024.pdf
