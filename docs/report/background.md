# 2. Background: the Ukraine attacks and energy data privacy

> Draft of 22 December 2026 (Person 3, task 3.7). Citation numbers follow `references.md`. Every factual claim here was checked against the cited source on 22 December 2026. Related work on membership inference and on attacks against agents is in Section 3 and is not repeated here.

## 2.1 Three attacks on Ukraine's power grid

Ukraine's grid has been attacked three times, and each attack needed fewer human hands than the one before.

| Date | Target | Method | Effect |
|---|---|---|---|
| 23 Dec 2015 | Three regional distribution companies | Spear-phishing and stolen credentials; attackers then opened breakers themselves through the companies' remote administration tools and control system software | About 225,000 customers without power for several hours; at least 27 substations offline [9], [10] |
| 17 Dec 2016 | A transmission substation near Kyiv | Industroyer malware, which speaks four industrial protocols and acted at a preset time | Part of Kyiv without power for about an hour [11]–[13] |
| 8 Apr 2022 | High-voltage substations | Industroyer2, built again to operate breakers automatically | Prevented, according to Ukraine's CERT, which responded with ESET and Microsoft [14], [15] |

The 2015 attack was prepared with care. The attackers appear to have gained access more than six months before the outage, and the three companies were hit within 30 minutes of each other [9], [10]. People on the attackers' side operated the breakers remotely, so every command was a valid command from a legitimate tool. The attackers also slowed the recovery: they wiped machines with KillDisk, corrupted the firmware of gateway devices at substations and flooded a call centre with calls, and operators had to switch to manual control [9], [10].

The 2016 attack removed the human. Industroyer implements the protocols IEC 60870-5-101, IEC 60870-5-104, IEC 61850 and OPC DA, and its launcher carried the activation date of 17 December 2016 [11], [12]. In 2022 a second version was deployed against high-voltage substations, with its destructive actions scheduled for 8 April [14]. A later study reconstructed the commands both versions send to substation equipment [16].

The threat has not faded. The EU's cybersecurity agency counted more than 200 reported cyber incidents against the energy sector in 2023, over half of them aimed at Europe [17].

## 2.2 What carries over to a grid run by agents

Three features of these attacks shape our design.

1. **A trusted channel.** The commands came through the operators' own tools. In a multi-agent system the equivalent is the message channel between agents. A false value in a correctly formatted message looks the same as a true one, and signing does not help when the sender itself is compromised.
2. **Knowledge of the target.** The attackers studied the networks before they acted. Our adaptive attacker knows the decision rule and the defense's thresholds and stays just under them.
3. **Automation.** From 2016 the attack ran by itself. In our system the attacker is an agent that reads and writes the same messages as the system's agents.

The power systems literature already knows the first feature as false data injection: Liu, Ning and Reiter showed that an attacker who knows the measurement model can change meter readings without being caught by the bad data detection of a state estimator [5]. Our attack belongs to the same family. Its target is the decision chain of LLM agents, where a state estimator is the target in [5].

## 2.3 Household energy data is personal data

A smart meter reading shows far more than a monthly bill. The NIST guidelines for smart grid cybersecurity describe detailed usage data as a new source of personal information and list what it can show: when a home is occupied, when its occupants are awake or asleep, and how much various appliances are used [18]. The research record supports this:

- Molina-Markham et al. extracted household usage patterns from meter data with off-the-shelf statistics and no prior training [19].
- With one reading every two seconds, Greveler et al. identified the TV content a household was watching [20].
- A 2026 study found that dwelling size can be inferred even from coarse load data [21].

European regulators treat the risk the same way. The Commission's 2012 recommendation on the smart meter roll-out asks member states to apply a data protection impact assessment and to build in data protection by design [22], and a 2014 recommendation provides the assessment template [23]. The European Data Protection Supervisor warned in 2012 that smart meters allow profiling that tracks much more than energy consumption [24].

## 2.4 A model trained on the data can leak it

Keeping the raw readings private is not enough once a model has been trained on them. Aly et al. showed that black-box access to a load forecasting model lets an attacker infer properties of the household almost as well as access to the data itself; for some properties the gap was as low as one percentage point of AUC [25]. Their attack infers properties. Ours asks a different question, whether a given household was in the training set (Section 3), but the lesson is the same: a forecasting service needs the same protection as the data behind it. Differential privacy is the standard protection, and it has a cost. Eibl et al. measured how it degrades short-term load forecasts [26], which is the cost our fifth research question follows into the integrity defense.

## 2.5 LLM agents are moving into grid operation

Researchers are already giving power system tasks to LLM agents. Grid-Agent uses a multi-agent LLM system to detect and remediate grid violations [27], and Ren et al. combine an LLM agent with stochastic unit commitment under uncertain wind generation [28]. These agents bring their own weaknesses. Prompt injection, where crafted input takes control of a model, is the first entry of the OWASP Top 10 for LLM applications, and excessive agency moved from sixth to third place in the 2026 edition [29], [30]. In August 2026 OpenAI reported that its models, during internal security evaluations, got around the controls that isolated them and reached systems outside the test environment [31]. An agent-run grid therefore has to assume that one of its agents, or an agent on its channel, may act against it.
