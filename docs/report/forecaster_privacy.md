# 6. Forecaster and Privacy Defense

> Draft of 22 December 2026 (Person 2, task 2.5). Citation numbers follow `references.md`. Official numerical results use `[TBD — Person 1 run log]` placeholders until Person 1 completes Runbook steps 3, 9, and 10 (`docs/RUNBOOK.md`).

## 6.1 Day-Ahead Household Forecaster

The day-ahead forecaster (`src/voltergeist/forecaster.py`) plays two roles in Voltergeist: it is the target of the privacy attack (membership inference) and, summed over the 30 community PV homes, it provides the Inspector and Challenger agents with their expected import/export reference for the integrity defense.

### Data split and window construction

Households are partitioned once by `data.split_households` (`data/processed/split.json`, `seed = 473`) into three disjoint groups (apart from the community subset):

- **Members (500 households):** includes the 30 community solar households plus 470 other eligible households. The forecaster trains **only** on members' 2023 data (`2023-01-01` to `2023-12-31`, cached in `data/processed/members_2023.pkl`).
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

Per-household 24-hour predictions for the 30 community PV homes are summed hour-by-hour into `import_fc_kw` and `export_fc_kw` and saved with UTC timestamps to `data/processed/forecast_eps_inf.csv` (and `forecast_eps8.csv`, `forecast_eps1.csv` for private models). In Task 2.2, once `forecast_eps_inf.csv` is produced from Person 1's official run, we compute absolute community forecast errors on all 2024 hours **excluding** the 200 test scenarios, set `INSPECTOR_THRESHOLDS["import_kw"]` and `INSPECTOR_THRESHOLDS["export_kw"]` in `src/voltergeist/config.py` to the 95th percentile of their respective error distributions, rerun `python -m voltergeist.presim --reference forecast`, and verify seasonal behavior with Person 3 (`analysis/energy_review.py --reference forecast`, Task 3.4).

### Table 6.1 — Forecaster MAE across privacy levels

The table below reports hourly import, export, and overall MAE (kW) alongside the seasonal-naive *same hour yesterday* baseline on identical windows (`results/forecaster_mae.csv`).

| Privacy budget ($\varepsilon$) | Actual $\varepsilon$ ($\delta = 10^{-5}$) | Evaluation split | Windows ($n$) | Import MAE (kW) | Export MAE (kW) | Overall MAE (kW) | Naive import MAE (kW) | Naive export MAE (kW) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| $\varepsilon = \infty$ (no DP) | $\infty$ | `members_2023` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| $\varepsilon = \infty$ (no DP) | $\infty$ | `members_2024` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| $\varepsilon = \infty$ (no DP) | $\infty$ | `nonmembers_2024` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| $\varepsilon = 8$ | `[TBD]` | `members_2023` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| $\varepsilon = 8$ | `[TBD]` | `members_2024` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| $\varepsilon = 8$ | `[TBD]` | `nonmembers_2024` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| $\varepsilon = 1$ | `[TBD]` | `members_2023` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| $\varepsilon = 1$ | `[TBD]` | `members_2024` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| $\varepsilon = 1$ | `[TBD]` | `nonmembers_2024` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

*Source placeholder: `[TBD — Person 1 run log, Runbook steps 3 and 9]`.*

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

**Limitation — window-level vs. household-level privacy.** Standard Opacus DP-SGD bounds the sensitivity of a **single training example**, which in our formulation is one 7-day forecasting window. Because each member household contributes up to ~358 overlapping windows during 2023, the formal $(\varepsilon, \delta)$ guarantee protects individual windows rather than entire households. Obtaining strict household-level (user-level) differential privacy would require grouping or clipping aggregated per-household gradients, which substantially increases noise and reduces forecast utility. We note this limitation explicitly when interpreting both Table 6.2 and the privacy–integrity trade-off.

**Coupling to integrity defense (RQ5).** The $\varepsilon = 1$ community forecast (`data/processed/forecast_eps1.csv`) is passed into the integrity experiments (`--reference forecast_eps1`) while keeping the Inspector thresholds calibrated for the non-private ($\varepsilon = \infty$) forecaster. This design isolates the unmitigated impact of introducing differential privacy into an existing microgrid anomaly-detection pipeline.

## 6.3 Membership Inference Baseline

Our statistical baseline (`src/voltergeist/mia.py`) implements the black-box **loss-threshold attack** of Yeom et al. [3], matching the threat model of an adversary who can query the forecasting service for 2023 hourly predictions without accessing model weights or training logs.

- **Per-window and per-household error:** For each household in `members`, `nonmembers`, and `auxiliary`, we compute the mean absolute forecast error across all 48 outputs on each valid 2023 window (`window_errors`). The **primary unit** is the household — the average error across all valid 2023 windows for that home (`household_errors`, kept importable for reuse). The **secondary unit** is the individual household-day (per-window error).
- **Scoring and threshold calibration:** Because a model typically fits its training members with lower error, the membership score is $s(h) = -\text{MAE}(h)$ (higher score indicates higher likelihood of membership). To operate a concrete binary classifier without peeking at target test labels, the decision threshold is calibrated on the held-out `auxiliary` non-member households as the $(1 - 0.10) = 90\text{th}$ percentile of their scores (targeting a 10% false positive rate).
- **Metrics and agent hand-off:** Across `members` ($y = 1$) and `nonmembers` ($y = 0$), we report **ROC-AUC** (`metrics.roc_auc`), **TPR at 10% FPR** (`metrics.tpr_at_fpr`), and **balanced accuracy** at the auxiliary-calibrated threshold, plus secondary household-day ROC-AUC and TPR at 10% FPR. Each run writes `results/mia_errors_eps<eps>.csv` with columns `household_id, error, group` (`member | nonmember | auxiliary`), which Caesar's LLM attacker agent (`src/voltergeist/mia_agent.py`, Task 4.4) consumes directly so both attacks are scored on identical households.

### Table 6.2 — Membership inference baseline results across privacy levels

| Privacy budget ($\varepsilon$) | Members / Non-members / Aux ($n$) | Household ROC-AUC | TPR @ 10% FPR | Aux-calibrated threshold (score) | TPR / FPR @ aux thr. | Balanced accuracy | Secondary day-level ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| $\varepsilon = \infty$ (no DP) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| $\varepsilon = 8$ | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| $\varepsilon = 1$ | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

*Source placeholder: `[TBD — Person 1 run log, results/mia_baseline.csv, Runbook step 10]`. Random guessing yields ROC-AUC $= 0.50$, TPR @ 10% FPR $= 0.10$, and balanced accuracy $= 0.50$.*
