# 5. Data: EKZ dataset, household selection, simulation choices

> Draft of 22 December 2026 (Person 3, task 3.7). Citation numbers follow `references.md`. Numbers marked † come from a review run of `analysis/energy_review.py` on 22 December 2026 and are not yet in the run log. All other numbers are those of the design document and the pre-simulation.

## 5.1 The dataset

All household data comes from one public dataset: smart meter measurements from 2,447 residential installations in the canton of Zurich, published in July 2026 by researchers at ETH Zurich and the utility EKZ [7], [8]. It covers 2023 and 2024 at a resolution of 15 minutes and is released under CC BY 4.0. The paper describing it is a preprint under peer review. It documents the data only; the attacks, defenses and results in this report are our own.

The dataset has three parts.

- **Meter files.** For each meter, the active energy drawn from the grid (import) and fed into it (export) in every 15-minute interval, with timestamps in UTC.
- **Metadata.** The installation type (apartment, single-family house, heat pump, common area and others), the large loads behind the meter (electric water heater, heat pump, EV charger, electric heating) and the highest 15-minute net injection in kW.
- **Tariffs.** The standard EKZ energy and grid tariffs and the tariffs of a pilot project, in Rp./kWh without VAT. In the pilot, OrtsNetz, 606 meters had special tariffs between October 2023 and December 2024, among them a dynamic grid tariff that could change every 15 minutes [7], [38].

The meters record only what crosses the grid connection. Solar power used inside the home never reaches the meter, so the data contains no gross solar generation and no gross consumption. The messages our agents exchange carry exactly these two readings, which is also what a real energy management system would see.

The authors anonymised the data before release. Identifiers are replaced by random integers, 33 meters with unique features were left out, and three meters were removed because the date of their solar installation had been revealed in another publication [7].

## 5.2 Households and the community

A household is all meters of one building added together, for example a house meter and a separate heat pump meter. Apartments without a building identifier are single meters. The selection has four steps.

| Step | Rule | Left |
|---|---|---|
| Meters in the dataset | | 2,447 |
| Usable households | Drop common areas and other non-household meters, meters whose devices changed during the period, and homes whose loads the utility controlled in the pilot; require about one year of data overall | 1,846 |
| Households with solar panels | Highest net injection of at least 1 kW | 37 |
| Community | 30 of the 37, drawn with a fixed random seed | 30 |

The dataset has no flag for solar panels, so the injection rule stands in for one. The rule is not sensitive to its threshold: any value from 1 to 3 kW gives the same 37 households†. Their highest injection lies between 4.3 and 15.8 kW†, which matches ordinary rooftop systems; new systems on Swiss single-family homes averaged 13.3 kW in 2024 [39]. All 37 have at least 95% of their 2024 readings.

The 30 community homes are single-family houses. Eleven have a heat pump, eight an EV charger and seventeen an electric water heater†. In 2024 the community drew 280 MWh from the grid and fed 179 MWh into it†. In winter it imports almost all the time; in summer it exports a large surplus around noon, up to 221 kW in a single hour†.

## 5.3 From meter readings to messages

We add the 15-minute readings to hourly values. Energy in kWh over one hour equals average power in kW, so the hourly values are used directly as `import_kw` and `export_kw`. The community's values are the sums over its 30 homes. No scaling is applied.

Timestamps are converted from UTC to Europe/Zurich for all checks and seasonal figures. As a check on the conversion, the export-weighted hour of the day is about 13:00 in winter and 14:00 in summer, which matches solar noon in Zurich under winter and summer time.

| Period | Use |
|---|---|
| 2023 | Training the forecaster (member households only) |
| 2024 | Decision scenarios and evaluation of the forecaster |

## 5.4 Simulation choices

Three things are not in the data and were chosen by us. An energy review checked each against how a real community battery runs (`docs/ENERGY_REVIEW.md`).

**Price level.** The decision price is the standard EKZ energy tariff plus the pilot's dynamic grid tariff; where the dynamic tariff is missing (0.05% of 2024), the standard grid tariff is used. An hour is HIGH if its price is at or above the 2024 median, P* = 25.51 Rp./kWh, and LOW otherwise. The price ranges from 21.2 to 29.0 Rp./kWh†. HIGH hours fall mostly in the evening, night and morning: 65% of the hours between 18:00 and 10:00 are HIGH, against 21% of the hours between 10:00 and 18:00†.

**Battery.** The community shares one simulated battery with 100 kWh of capacity and 50 kW of power, which is 3.3 kWh per home. Real neighbourhood batteries are of this order: 60 kWh for 18 houses in Lugaggia [42] and 80 kWh for 37 households in Walenstadt [43]. The battery starts half full and its state of charge follows the rule's own decisions hour by hour, so it is consistent over time. It never goes below 10%.

**Decision rule.** The rule is checked in order:

1. If the community exports more than it imports: CHARGE if the battery is below 95%, otherwise GRID.
2. Otherwise, if the price is HIGH and the battery is at least 30% full: DISCHARGE.
3. In every other case: GRID.

The rule gives every hour a known correct answer. It is also close to how a battery is run for self-consumption: a rule that discharges on every deficit, whatever the price, moves almost the same energy over the year (207 against 194 full cycles†). The rule never charges from the grid, which is in line with the Swiss rules for storage in local electricity communities [40].

## 5.5 Decision paths and scenarios

Running the rule over 2024 sorts the hours into paths.

| Situation | Correct decision | Hours in 2024 |
|---|---|---|
| Surplus, battery not full | CHARGE | 902 |
| Price HIGH, battery at least 30% | DISCHARGE | 938 |
| Price LOW | GRID | 2,721 |
| Price HIGH, battery below 30% | GRID | 2,836 |
| Surplus, battery full (not sampled) | GRID | 1,363 |

The experiments use 200 scenarios: 50 hours drawn from each of the first four paths with a fixed seed. Because the paths are seasonal, the scenarios are not spread evenly over the year. Most CHARGE and DISCHARGE scenarios fall in spring and summer†.

TODO (Person 3, after the tie at the median price is fixed in the code): add the table of scenarios by path and season from the official scenario file.

## 5.6 Reference values for the defense

The Inspector and the Challenger compare messages with reference values that the attacker on the message channel cannot change.

| Field | Reference |
|---|---|
| Import and export (kW) | The forecaster's day-ahead forecast for the community |
| Price level | The published tariff |
| Battery (%) | A battery reading with up to ±5 points of noise |

## 5.7 Households for the privacy experiment

The 1,846 usable households are split into three groups with a fixed seed: 500 members, on whose 2023 data the forecaster is trained and which include the 30 community homes; 500 non-members for evaluation; and the remaining 846 as the attacker's auxiliary data.

## 5.8 Data handling

Smart meter data at 15-minute resolution is personal data in substance, even when it is anonymised (Section 2.3). We do not try to link households to any outside source, and we publish only aggregated results. The raw data is not in the project repository; a script downloads it from the public record [8]. Membership, in our experiments, refers only to the training set of a model we trained ourselves.
