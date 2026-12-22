# 8.x Energy limitations

> Draft of 22 December 2026 (Person 3, task 3.7), for the section "Discussion and limitations" that Caesar leads. Citation numbers follow `references.md`. Numbers marked † come from a review run of `analysis/energy_review.py` and are not yet in the run log.

The microgrid is a simulation built on real meter data, and several of its energy features are simpler than a real community's.

**The battery is simulated, small and lossless.** The dataset contains no battery, so its state of charge comes from our own rule. At 100 kWh for 30 homes it is of the same order as real neighbourhood batteries [42], [43], but small for this community: it stores about 12% of the yearly solar surplus†, is full in 42% of summer hours† and is below the discharge limit in 89% of winter hours†. It returns all the energy put into it, where real lithium-ion systems return about 85% to 90% [39], [46]. A larger or lossy battery would change how many hours fall on each decision path. It would not change what the experiments measure, which is whether corrupted messages move the agents away from the rule's answer.

**The community is not a real neighbourhood.** The 30 homes are drawn from one utility's customers and are not neighbours on one feeder, so there are no network limits and no losses between them. All 30 have solar panels, where 12% of the single-family-house meters in the dataset do†. A real street would have a much smaller midday surplus and fewer hours in which charging is the correct decision. The dataset's authors also note that its single-family houses use more electricity than is typical [7], and all homes belong to one canton.

**The meters show only net flows.** They record what crosses the grid connection. Solar power used inside a home is invisible, so gross generation and self-consumption cannot be computed, and the forecaster predicts net import and export.

**The price is a constructed signal.** It adds the standard energy tariff to the dynamic grid tariff of a pilot project. No customer had both, since pilot homes on the dynamic grid tariff paid a flat energy tariff [8], and the price leaves out levies and VAT. Its HIGH and LOW levels differ by 3.3 Rp./kWh on average†. The decision value we report is therefore a notional figure. It also credits charging with the full price of the stored energy, although surplus sent to the grid is paid for too (15.25 to 16.25 Rp./kWh at EKZ in 2024 [37]).

**Decisions are hourly and one at a time.** Peaks inside an hour are averaged out, and each scenario is a single decision. A wrong decision does not carry over into the battery's state for the following hours, as it would in operation.

These limits bound what the results say about real grids. They do not affect the comparison between conditions, because every condition runs on the same 200 hours.
