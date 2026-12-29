# 1. Introduction

> Draft of 22 December 2026 (Person 3, task 3.7). Citation numbers follow `references.md` and will be renumbered when the report is assembled. The main results were added on 30 December 2026.

On 23 December 2015, attackers switched off the electricity of about 225,000 customers in Ukraine. They did it through the grid operators' own control software, after months inside the companies' networks [9], [10]. A year later the Industroyer malware repeated the attack near Kyiv without a person at the keyboard: it spoke the grid's industrial protocols and opened breakers at a preset time [11], [13]. Both attacks worked because the commands arrived through a channel the system trusted.

Power systems are now getting a new kind of operator. Researchers have built multi-agent systems in which large language models (LLMs) detect and repair grid violations [27] or help schedule generators under uncertain wind output [28]. Agents in such systems act on what other agents tell them. An attacker who can change those messages needs no stolen operator account, and the attacker can itself be an agent. Prompt injection is the first entry in the OWASP list of risks for LLM applications, and excessive agency rose from sixth to third place in the 2026 edition [29], [30].

Energy data adds a second problem. A household's smart meter readings show when the home is occupied, when its occupants sleep and how much their appliances are used [18]. A forecasting model trained on such readings can leak them through its answers alone [25]. A grid run by agents needs forecasts, so the forecasting service becomes a target as well.

This report studies both problems in one system. We simulate a neighbourhood microgrid of 30 real Swiss households with rooftop solar panels [7] and one shared battery. Every hour, LLM agents exchange meter readings and prices, and a coordinator agent decides whether the battery should charge, discharge or stay idle. A fixed rule gives the correct decision for every hour, so wrong decisions can be counted. An attacker agent then attacks the system in two ways taken from the course material:

- **AutoInject** [1] changes the content of the messages between agents so that the coordinator decides wrongly. We run a random version and an adaptive version that knows the decision rule and the defense.
- **Membership inference** [2], [3] queries the forecasting model to find out which households' data it was trained on.

We pair each attack with a defense. Inspector and Challenger agents [1] check the messages and the decision against reference values. Training with differential privacy (DP-SGD) [4] limits what the forecaster remembers about a single household. The two defenses meet at the forecaster, because its day-ahead forecast is also the Inspector's reference. Stronger privacy makes the forecast less accurate, and a less accurate reference weakens the integrity defense.

The experiments answer five questions:

- **RQ1.** How much does random AutoInject lower the share of correct decisions as its rate grows?
- **RQ2.** How many corrupted messages do the Inspector and Challenger catch, how much accuracy do they recover, and what do they cost on clean messages?
- **RQ3.** How far can an adaptive attacker that knows the Inspector's thresholds get past the defense?
- **RQ4.** Can an attacker agent that only queries the forecaster infer membership better than the classic loss threshold attack?
- **RQ5.** How much does DP-SGD reduce membership inference, and how much does the resulting loss in forecast quality weaken the integrity defense?

The project makes three contributions. First, it builds a testbed in which the messages between agents are structured numeric fields taken from real meter data, so the defense can be scored per message and per field. Second, it runs the attacker as an agent in both attacks and compares it with coded baselines: an oracle for the adaptive attack and the loss threshold attack for membership inference. Third, it measures the cost that a privacy defense imposes on an integrity defense when both depend on the same model.

The results show how much the knowledge of the attacker matters. An attacker that knows the reference values lowers correct decisions from 95% to 55%, and the defense brings them back to 82.5% (RQ3). Training with differential privacy at ε = 1 reduces the share of training homes found by the strongest attack from 44% to 3%, with no visible loss in the integrity defense (RQ5).

The rest of the report is organised as follows. Section 2 gives the background on the Ukraine attacks and on the privacy of energy data. Section 3 covers related work. Section 4 describes the system design, Section 5 the data and Section 6 the forecaster and the privacy defense. Section 7 reports the experiments and results, Section 8 discusses them and their limitations, and Section 9 concludes.

TODO (assembly): check the section numbers against the final layout.
