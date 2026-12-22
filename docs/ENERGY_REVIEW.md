# Energy review of the simulation choices

Person 3, tasks 3.1 and 3.4 · 22 December 2026

This review checks four simulation choices against how a real community battery would run, and checks the Inspector thresholds by season. The numbers come from `analysis/energy_review.py`, which runs the project's own code on all 8,784 hours of 2024. They are review runs. None of them is an official result, and none belongs on a results slide.

## Summary

The four choices hold up. The battery, the rule and the solar rule need no change. One code change is needed before Person 1 reproduces the pre-simulation, and three points should be stated in the report.

| Choice | Verdict | Recommendation | Decides |
|---|---|---|---|
| Battery: 100 kWh, 50 kW for 30 homes | Realistic for a small neighbourhood battery. It is small for this community: it stores 12% of the yearly solar surplus. | Keep. State the size and the missing losses as limitations. | Caesar |
| Price level: HIGH at or above the 2024 median | Works as a signal. HIGH hours are mostly evening, night and morning, so "discharge when HIGH" shifts solar power into the dark hours. | **Fix the tie at the median** (below). State that no customer was billed this price mix. | Caesar |
| The rule: charge on surplus, discharge when HIGH and at least 30% full | Close to how a battery is run for self-consumption. A pure self-consumption rule moves almost the same energy. | Keep. | Caesar |
| Solar rule: a home has PV if it ever exported at least 1 kW | Robust. The count stays 37 for any threshold from 1 to 3 kW. | Keep. State that all 30 homes have PV, which a real neighbourhood would not. | Caesar |
| Decision value (`rules.value`) | Overstates the value of charging, because surplus sent to the grid is also paid for. | Call it a notional value in the report, or subtract the feed-in price. | Caesar |
| Inspector thresholds (task 3.4) | With one kW threshold per field, the check behaves very differently in winter and summer. | Set and report thresholds by season once the forecaster exists. | Person 2 |

### The one change needed now: a tie at the median price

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
python analysis/energy_review.py --reference forecast   # after task 2.1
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
| 200 | 50 | 1,156 | 1,394 | 20% | 155 |
| 400 | 50 | 1,351 | 1,780 | 26% | 104 |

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
- The sum ranges from 21.2 to 29.0 Rp./kWh. HIGH hours average 26.9 Rp./kWh and LOW hours 23.5 Rp./kWh, a gap of 3.3 Rp./kWh.

**When the price is HIGH.** Between 18:00 and 10:00, 65% of hours are HIGH. Between 10:00 and 18:00, 21% are. Of the hours with a solar surplus, 73% are LOW. HIGH therefore mostly means "no sun", and discharging at HIGH moves stored solar power into the evening and night. By season the HIGH share is 53% (winter), 58% (spring), 52% (summer) and 37% (autumn).

![Share of HIGH hours by local hour](figures/energy_review/price_high_share_by_hour.png)

**Points for the report.**

- No customer was billed this mix. Every pilot home on the dynamic grid tariff had a flat pilot energy tariff, not the standard one with high and low hours [8]. The price is a constructed signal.
- A gap of 3.3 Rp./kWh would not pay for a battery by itself: a 10% to 15% loss on energy worth about 25 Rp./kWh costs about as much. A real community battery earns its keep by raising self-consumption, and the rule does that.
- Swiss rules for local electricity communities forbid a battery to charge from the grid and sell into the community as a routine [10]. The rule never charges from the grid, so it is in line with them.

**Recommendation.** Keep the median threshold and fix the tie described in the summary.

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

## 6. Seasonal check of the Inspector thresholds (task 3.4, preliminary)

This check uses the reference "same hour yesterday", because the forecaster is not built yet. It covers the 8,560 hours of 2024 outside the 200 scenarios, the same hours task 2.2 will use. The command above repeats it with the forecast.

**The reference error depends on the season.**

| 95th percentile of the error, kW | Winter | Spring | Summer | Autumn | Year |
|---|---|---|---|---|---|
| import_kw (threshold now: 10) | 27 | 25 | 14 | 26 | 24 |
| export_kw (threshold now: 20) | 22 | 96 | 103 | 52 | 75 |

**So one threshold per field behaves differently by season.** With the thresholds now in `config.py`:

| | Winter | Spring | Summer | Autumn |
|---|---|---|---|---|
| Clean import values flagged | 39% | 34% | 12% | 34% |
| Corrupted import values caught | 73% | 46% | 16% | 49% |
| Clean export values flagged | 6% | 25% | 25% | 13% |
| Corrupted export values caught | 7% | 28% | 32% | 14% |

![Thresholds by season](figures/energy_review/thresholds_by_season.png)

The cause is a mismatch of units. AutoInject shifts a value by 10% to 50%, and the threshold is a fixed number of kW. When the value is small, even a 50% shift stays under the threshold. That is the case for import in 86% of summer hours and for export in 97% of winter hours.

**The rule of task 2.2 does not remove this.** Setting each threshold to the yearly 95th percentile (24 kW and 75 kW with this reference) brings false alarms to 5% overall, but unevenly: 8% in winter and 0.5% in summer for import, 0.2% in winter and 9% in summer for export. It catches 16% of corrupted import values and 6% of corrupted export values over the year. A percentile per season evens out the false alarms at 5% and catches about as little (15% and 5%).

**Effect on decisions.** These rates include the Challenger. Each season has about 2,100 hours, and every message is attacked (Pm = 1).

| Correct decisions | Winter | Spring | Summer | Autumn |
|---|---|---|---|---|
| Attack, no defense | 94% | 82% | 70% | 78% |
| Attack, defense with current thresholds | 95% | 90% | 92% | 93% |
| No attack, defense with current thresholds | 96% | 91% | 94% | 94% |

The attack does the most damage in summer, where more hours sit close to the charge and discharge conditions. The defense recovers most of it in every season, and costs four to nine points on clean messages.

**The 200 scenarios are not spread evenly over the year.** They are sampled by path, and the paths are seasonal:

| Path | Winter | Spring | Summer | Autumn |
|---|---|---|---|---|
| CHARGE | 4 | 16 | 22 | 8 |
| DISCHARGE | 2 | 18 | 24 | 6 |
| GRID, battery low | 10 | 17 | 7 | 16 |
| GRID, price LOW | 17 | 6 | 6 | 21 |

**For Person 2.** When the forecast exists:

1. Look at the error percentiles by season before fixing one number per field.
2. If they differ as much as here, set thresholds by season, or as a share of the reference value with a floor in kW.
3. Report false alarms and catches by season, next to the yearly figures.

Person 3 reruns this section with `--reference forecast` as soon as `data/processed/forecast_eps_inf.csv` exists.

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
