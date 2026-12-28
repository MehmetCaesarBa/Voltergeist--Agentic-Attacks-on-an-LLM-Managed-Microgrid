# 6. Forecaster and Privacy Defense

> Draft of 22 December 2026 (Person 2, task 2.5). Updated on 28 December 2026 with the official results of Person 1 and with Section 6.4 (Caesar). Citation numbers follow `references.md`. Every number comes from the files in `docs/results/`.

## 6.1 Day-Ahead Household Forecaster

The day-ahead forecaster (`src/voltergeist/forecaster.py`) plays two roles in Voltergeist: it is the target of the privacy attack (membership inference) and, summed over the 30 community PV homes, it provides the Inspector and Challenger agents with their expected import/export reference for the integrity defense.

### Data split and window construction

Households are partitioned once by `data.split_households` (`data/processed/split.json`, `seed = 473`) into three disjoint groups (apart from the community subset):

- **Members (500 households, 447 with at least one complete 2023 window):** includes the 30 community solar households plus 470 other eligible households. The forecaster trains **only** on members' 2023 data (`2023-01-01` to `2023-12-31`, cached in `data/processed/members_2023.pkl`).
- **Non-members (500 households):** never seen during training; used both for out-of-sample 2024 forecast evaluation and as negative targets in membership inference.
- **Auxiliary (remaining eligible households):** held-out known non-members used solely by the attacker to calibrate the loss-threshold attack and summarize the non-member error distribution for the LLM MIA agent.

For each household and each day that has seven complete preceding days, we construct one supervised forecasting window:

- **Input vector ($343$ features):** the previous $168$ hourly net grid import values (kWh/h), the previous $168$ hourly net grid export values (kWh/h), and a $7$-dimensional one-hot encoding of the target day's local weekday (`Europe/Zurich`) [7], [8].
- **Target vector ($48$ outputs):** the next day's $24$ hourly import values and $24$ hourly export values.

Windows containing any missing or non-finite value are dropped during training and evaluation. For 2024 evaluation and community reference generation, the final $168$ hours of 2023 are prepended to each household's 2024 series so that January 1–7, 2024 have full 7-day histories and every hour of the study year receives a prediction. At inference time for the community reference, rare missing meter hours (allowed by the 95% coverage filter) are filled via forward-fill, backward-fill, and zero fallback to ensure the reference CSV contains zero NaNs.

### Model architecture and optimization

We use a plain fully connected MLP (`ForecasterMLP`):

$$343 \rightarrow 256 \rightarrow 256 \rightarrow 48$$

with ReLU activations between linear layers and **no BatchNorm or Dropout**, ensuring strict compatibility with Opacus per-sample gradient hooks [33]. Training minimizes mean absolute error (`nn.L1Loss`) using Adam (`lr = 1e-3`), batch size `512`, `20` epochs, and fixed random seed `473`. At inference time, predictions are clamped to $\ge 0\text{ kW}$.

### Community forecast and Inspector threshold calibration

Per-household 24-hour predictions for the 30 community PV homes are summed hour-by-hour into `import_fc_kw` and `export_fc_kw` and saved with UTC timestamps to `data/processed/forecast_eps_inf.csv` (and `forecast_eps8.csv`, `forecast_eps1.csv` for private models). The Inspector limits come from this forecast. Over the 8,584 hours of 2024 outside the 200 test scenarios, the 95th percentile of the absolute error of the non-private forecast is 22.6 kW for import and 65.7 kW for export, and these values are set as `INSPECTOR_THRESHOLDS` in `config.py` (`python -m voltergeist.thresholds`). The error changes with the season. The same percentile is 20.6 kW for export in winter and 83.7 kW in spring, which Section 8 discusses as a limitation (`docs/ENERGY_REVIEW.md`, Section 6).

### Table 6.1 — Forecaster MAE across privacy levels

The table reports hourly import, export and overall MAE (kW) next to the *same hour yesterday* baseline on identical windows.

| Privacy budget ($\varepsilon$) | Actual $\varepsilon$ ($\delta = 10^{-5}$) | Evaluation split | Windows ($n$) | Import MAE | Export MAE | Overall MAE | Naive import MAE | Naive export MAE | Naive overall MAE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| $\varepsilon = \infty$ (no DP) | $\infty$ | `members_2023` | 158,625 | 0.1932 | 0.0130 | 0.1031 | 0.2592 | 0.0242 | 0.1417 |
| $\varepsilon = \infty$ (no DP) | $\infty$ | `members_2024` | 137,390 | 0.2292 | 0.0394 | 0.1343 | 0.2898 | 0.0389 | 0.1643 |
| $\varepsilon = \infty$ (no DP) | $\infty$ | `nonmembers_2024` | 133,043 | 0.2417 | 0.0025 | 0.1221 | 0.2936 | 0.0018 | 0.1477 |
| $\varepsilon = 8$ | 7.9973 | `members_2023` | 158,625 | 0.2168 | 0.0236 | 0.1202 | 0.2592 | 0.0242 | 0.1417 |
| $\varepsilon = 8$ | 7.9973 | `members_2024` | 137,390 | 0.2460 | 0.0383 | 0.1422 | 0.2898 | 0.0389 | 0.1643 |
| $\varepsilon = 8$ | 7.9973 | `nonmembers_2024` | 133,043 | 0.2567 | 0.0043 | 0.1305 | 0.2936 | 0.0018 | 0.1477 |
| $\varepsilon = 1$ | 0.9953 | `members_2023` | 158,625 | 0.2251 | 0.0268 | 0.1260 | 0.2592 | 0.0242 | 0.1417 |
| $\varepsilon = 1$ | 0.9953 | `members_2024` | 137,390 | 0.2553 | 0.0415 | 0.1484 | 0.2898 | 0.0389 | 0.1643 |
| $\varepsilon = 1$ | 0.9953 | `nonmembers_2024` | 133,043 | 0.2636 | 0.0061 | 0.1349 | 0.2936 | 0.0018 | 0.1477 |

*Source: `docs/results/forecaster_mae.csv`.*

**The forecaster is useful.** On homes it never saw, in a year it never saw, the non-private model has an overall MAE of 0.122 kW against 0.148 kW for the naive forecast, 17% lower. The gain comes from import. For export the model is no better than the naive forecast in 2024 (0.0394 against 0.0389 kW for members). Most homes export nothing, and for them the naive forecast is exact.

**Privacy costs accuracy, but the model stays better than the naive forecast.** On the same unseen homes the MAE rises by 7% at $\varepsilon = 8$ and by 11% at $\varepsilon = 1$. Both private models remain below the naive error, by 12% and 9%. On the training data itself the loss is larger, 17% and 22%. DP-SGD therefore removes more of the fit to the training homes than of the ability to predict new ones, which is the effect a defense against membership inference should have.

## 6.2 Differential Privacy Defense (DP-SGD)

To defend against membership inference, we train two differentially private variants of `ForecasterMLP` using **DP-SGD** [4] via **Opacus 1.6.0** [33]:

```python
privacy_engine.make_private_with_epsilon(
    module=model,
    optimizer=optimizer,
    data_loader=loader,
    epochs=20,
    target_epsilon=eps,   # 8.0 and 1.0
    target_delta=1e-5,
    max_grad_norm=1.0,
)
```

All architectural and optimization hyperparameters remain identical to the non-private ($\varepsilon = \infty$) baseline so that differences in forecast MAE, membership inference leakage, and downstream integrity accuracy isolate the effect of privacy noise. After training, the Opacus `_module` wrapper is removed before saving the model checkpoint (`results/forecaster_eps8.pt`, `results/forecaster_eps1.pt`), and the achieved privacy budget reported by `privacy_engine.get_epsilon(delta=1e-5)` is logged alongside the MAE results.

**Limitation — window-level vs. household-level privacy.** Standard Opacus DP-SGD bounds the sensitivity of a **single training example**, which in our formulation is one 7-day forecasting window. Because each member household contributes about 355 overlapping windows on average during 2023, the formal $(\varepsilon, \delta)$ guarantee protects individual windows rather than entire households. Obtaining strict household-level (user-level) differential privacy would require grouping or clipping aggregated per-household gradients, which substantially increases noise and reduces forecast utility. NIST SP 800-226 gives general guidance on reading such guarantees [53]. Section 6.4 shows that this limit is visible in practice, because an attack on whole households still finds some members at $\varepsilon = 8$.

**Coupling to integrity defense (RQ5).** The $\varepsilon = 1$ community forecast (`data/processed/forecast_eps1.csv`) is passed into the integrity experiments (`--reference forecast_eps1`) while keeping the Inspector thresholds calibrated for the non-private ($\varepsilon = \infty$) forecaster. This design isolates the unmitigated impact of introducing differential privacy into an existing microgrid anomaly-detection pipeline.

## 6.3 Membership Inference: Loss-Threshold Baseline

Our first attack (`src/voltergeist/mia.py`) is the black-box **loss-threshold attack** of Yeom et al. [3]. The attacker can query the forecasting service for 2023 predictions and knows the home's readings, but sees neither the model weights nor the training log.

- **Error per household.** For each home we compute the mean absolute forecast error over all 48 outputs and all valid 2023 windows. The household is the primary unit. The single household-day is the secondary unit.
- **Score.** A model usually fits its training homes better, so the membership score is $s(h) = -\text{MAE}(h)$.
- **Fair comparison of the two groups.** The random split put 32 of the 500 members but only 1 of the 500 non-members into the group of homes with solar panels. These homes have a different error level, so an attacker could score by recognising solar panels. All main scores therefore use homes without solar panels, which leaves 421 members, 445 non-members and 767 auxiliary homes. The scores on all homes stay in the results file (`all_` columns).
- **Metrics.** The main score is the **true positive rate at 1% false positives** (TPR @ 1% FPR), as Carlini et al. [48] argue that an attack is a threat when it identifies some members with confidence, which an average such as ROC-AUC hides. We also report ROC-AUC, TPR @ 10% FPR, and the balanced accuracy at a threshold that the attacker sets on the auxiliary homes. The two TPR scores use the best threshold on the evaluated homes and are therefore slightly favourable to the attacker.

### Table 6.2: Loss-threshold attack across privacy levels

| Privacy budget ($\varepsilon$) | TPR @ 1% FPR | ROC-AUC | TPR @ 10% FPR | Aux. threshold (score) | TPR / FPR at aux. threshold | Balanced accuracy | Day-level ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| $\varepsilon = \infty$ (no DP) | 1.4% | 0.526 | 16.4% | -0.0278 | 12.6% / 7.6% | 0.525 | 0.522 |
| $\varepsilon = 8$ | 1.4% | 0.519 | 15.7% | -0.0291 | 11.6% / 7.6% | 0.520 | 0.517 |
| $\varepsilon = 1$ | 1.7% | 0.518 | 15.2% | -0.0300 | 11.6% / 7.6% | 0.520 | 0.516 |

*Source: `docs/results/mia_baseline.csv`. Guessing gives 1%, 0.50, 10% and 0.50.*

This attack is close to guessing at every privacy level, and DP-SGD changes almost nothing. Read alone, the table would suggest that the forecaster does not leak. Section 6.4 shows that this conclusion is wrong. The attack asks whether a home's error is low, but homes differ in how hard they are to predict, and this difference hides the small gain that training gives to a member. Watson et al. [50] describe the same problem and propose to correct each score for the difficulty of the sample.

A simple correction uses the home's second year. The model never saw 2024, so a home that is predicted much better in 2023 than in 2024 was probably a member. This raises TPR @ 1% FPR to 2.9% and ROC-AUC to 0.583 without DP, and falls to 0.0% and 0.2% at $\varepsilon = 8$ and $\varepsilon = 1$ (`cal_` columns).

## 6.4 Membership Inference with Shadow Models

The stronger attack (`src/voltergeist/mia_shadow.py`) asks whether the error is low *for this home*. It is an offline version of the likelihood-ratio attack LiRA [48], which Johansson et al. [51] have applied to forecasting models.

1. The attacker trains 16 shadow models with the architecture, training length and privacy level of the attacked model.
2. For every candidate home $h$, it takes the errors of the shadow models that did not train on $h$. Their mean $\mu_h$ and standard deviation $\sigma_h$ describe the error to expect if the home was not used.
3. The score is $s(h) = (\mu_h - \text{MAE}(h)) / \sigma_h$. A high score means that the attacked model knows the home better than it should.

We test two attackers. The **auxiliary** attacker trains its shadow models only on homes it knows were not used, the same knowledge as in Section 6.3. The **candidates** attacker trains on random halves of the 893 candidate homes, so it also holds the data of the other candidates. The private shadow models use the same clipping bound and the noise level that Opacus computes for the same budget, with a faster implementation of the per-example clipping for this architecture.

**Control.** The same attack also runs on a model trained only on auxiliary homes. It used none of the candidates, so the attack must fail there. If it did not, the score would reflect a difference between the two groups and not training.

### Table 6.3: Shadow-model attack across privacy levels

| Privacy budget ($\varepsilon$) | Shadow models trained on | TPR @ 1% FPR [95% CI] | ROC-AUC | TPR @ 10% FPR | Control: TPR @ 1% FPR [95% CI] | Control: ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| $\varepsilon = \infty$ (no DP) | auxiliary | 44.2% [39.5, 49.0] | 0.896 | 67.5% | 1.9% [1.0, 3.7] | 0.478 |
| $\varepsilon = \infty$ (no DP) | candidates | 34.9% [30.5, 39.6] | 0.904 | 71.0% | 0.2% [0.0, 1.3] | 0.468 |
| $\varepsilon = 8$ | auxiliary | 9.3% [6.9, 12.4] | 0.665 | 33.5% | 0.5% [0.1, 1.7] | 0.476 |
| $\varepsilon = 8$ | candidates | 8.8% [6.4, 11.9] | 0.679 | 30.9% | 0.0% [0.0, 0.9] | 0.463 |
| $\varepsilon = 1$ | auxiliary | 3.3% [2.0, 5.5] | 0.597 | 20.0% | 0.9% [0.4, 2.4] | 0.493 |
| $\varepsilon = 1$ | candidates | 1.7% [0.8, 3.4] | 0.606 | 19.7% | 0.7% [0.2, 2.1] | 0.487 |

*Source: `docs/results/mia_shadow.csv`. 421 members and 445 non-members without solar panels, Wilson intervals in percent. They do not include the uncertainty of the threshold.*

**Without DP the forecaster leaks strongly.** The auxiliary attacker finds 44% of the member homes at 1% false positives, about 31 times as many as the loss threshold on the same model, homes and errors. It needs no access beyond that of Section 6.3. The control stays near guessing, so the result comes from training and not from a difference between the groups.

**DP-SGD removes most of the leak.** At $\varepsilon = 8$ both attackers find 9% of the members. This is far lower, but the intervals still exclude the 1% of guessing. At $\varepsilon = 1$ they find 2% to 3%, and only one of the two intervals still excludes 1%. A ROC-AUC of about 0.60 shows that a small signal remains. This fits the window-level guarantee of Section 6.2, which does not bound what all windows of one home reveal together.

**The choice of attack decides the conclusion.** With the loss threshold alone we would have reported that the model does not leak and that DP brings no benefit. A privacy claim should therefore rest on a strong attack.

**Limits of this attack.** We use 16 shadow models, where Johansson et al. use 64 [51], and we do not run the online version of LiRA or RMIA [49]. The values should be read as a lower limit of the leak, because a stronger attack could find more at every privacy level. The attacker also knows the architecture and the training settings.
