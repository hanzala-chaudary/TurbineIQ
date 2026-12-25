# TurbineIQ v11.0 — research notes and model card

This document explains what the public application estimates, how its reported results were obtained, and what the results do **not** establish. It describes the current v11.0 implementation; earlier configurations are retained in the repository and Git history for reproducibility.

## 1. Dataset and measurement contract

[Gas Turbine CO and NOx Emission Data Set](https://doi.org/10.24432/C5WC95), UCI Machine Learning Repository (2019), includes 36,733 hourly-aggregated measurements from 2011–2015. Within-year records are chronological, but the released rows have no exact timestamps. The first 24 observations of each evaluated year are used as a history warm-up for monitoring.

| Field | Meaning | Unit |
|---|---|---|
| AT | Ambient temperature | °C |
| AP | Ambient pressure | mbar |
| AH | Relative humidity | % |
| AFDP | Air filter differential pressure | mbar |
| GTEP | Gas turbine exhaust pressure | mbar |
| TIT | Turbine inlet temperature | °C |
| TAT | Turbine after temperature | °C |
| TEY | Turbine energy yield | MWh |
| CDP | Compressor discharge pressure | bar |
| CO | Carbon monoxide concentration (target) | mg/m³ |
| NOX | Nitrogen oxides concentration (target) | mg/m³ |

The project retains 478 humidity readings above 100% in the archived development data for reproducibility; none occur in 2015. The new-input validation rejects humidity outside 0–100%. The data archive remains unchanged. The dataset license is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## 2. Two distinct prediction tasks

- **Sensor-only estimation:** Linear Regression and XGBoost consume the nine current readings (XGBoost additionally uses derived features). No measured CO or NOx history is required.
- **History-assisted one-step monitoring:** Histogram Gradient Boosting uses the current nine readings, derived engineering features, sensor lags and changes, plus lagged and rolling statistics of previously measured CO and NOx over the last 24 records. The current target values are masked and excluded. This requires continuously available prior emissions measurements; a 24-record window is not necessarily 24 hours.
- **Persistence benchmark:** Repeating the previous measured value provides an intentionally simple temporal benchmark; it is not a sensor-only method.

The history-assisted model is not a multi-step forecast, and the experiment does not simulate an instrument-free deployment or prediction using its own previous predictions.

## 3. Training and evaluation

The project's annual rolling evaluation selects configurations using 2012, 2013 and 2014 validation years, with only earlier years available for fitting each fold. This is a project-specific protocol, distinct from the dataset's suggested first-three-years/last-two-years split. Final model comparisons use a common retrospective 2015 subset (7,360 rows after the first 24).

| Model | Fitted development years | Key details |
|---|---|---|
| Linear Regression | 2011–2014 | Linear baseline with nine measurements |
| XGBoost, CO | 2011–2014 | Depth 7, learning rate 0.07, 100 trees, engineered features |
| XGBoost, NOx | 2014 | Same selected tree settings, one-year training window |
| HGB, CO | 2011–2014 | 160 maximum iterations, 15 maximum leaf nodes, L2 regularization 5 |
| HGB, NOx | 2011–2014 | 160 maximum iterations, 63 maximum leaf nodes, L2 regularization 5 |

XGBoost settings are selected by mean annual validation RMSE. The HGB implementation uses internal random early stopping within its training period. The chosen HGB monitoring configuration is selected from archived annual experiments using pre-2015 validation errors; 2015 was previously examined in earlier project stages.

### Retrospective scores

All four rows refer to the same eligible 2015 evaluation rows. Different methods have access to different input information and, for NOx XGBoost, a different training window.

| Method | CO R² | NOx R² |
|---|---:|---:|
| Linear Regression | 0.3235 | 0.2449 |
| XGBoost | 0.4808 | 0.3391 |
| Persistence | 0.3394 | 0.7595 |
| History-assisted HGB | 0.7071 | 0.8884 |

| Selected HGB metric | CO | NOx |
|---|---:|---:|
| Validation RMSE (mg/m³) | 1.0870 | 3.7794 |
| 2015 RMSE (mg/m³) | 1.2090 | 3.6773 |
| 2015 MAE (mg/m³) | 0.4996 | 2.2172 |
| 2015 mean prediction bias (mg/m³; predicted minus measured) | −0.1797 | +0.7934 |

Source: [monitoring_report.json](../monitoring_report.json), [models/compare.json](../models/compare.json) and the comparison implementation in [monitoring_dashboard.py](../monitoring_dashboard.py). Higher R² is better; lower RMSE and MAE are better. These results describe the fitted models for the available historical records, not an independent prospective trial.

## 4. Input and export behavior

Use templates provided by the application. For sensor-only batch inference, the required CSV headers are:

```text
AT,AP,AH,AFDP,GTEP,TIT,TAT,TEY,CDP
```

For history-assisted upload, exactly 24 prior data rows are required, in chronological order from oldest to newest:

```text
sequence,AT,AP,AH,AFDP,GTEP,TIT,TAT,TEY,CDP,CO,NOX
```

The sequence must be 1 through 24, with no gaps or duplicates. Header order may differ, but names are required. Sequence checks do not establish actual time order. Current readings are entered separately in the application. The system validates required numeric data, finite values, physical checks and row counts. It checks model-specific training ranges, but independently bounded inputs may still form an implausible joint operating point.

CSV exports retain raw predictions and separately flag negative estimates and out-of-range inputs for diagnostic review. A negative emission estimate is physically invalid; do not interpret it as a concentration.

## 5. Engineering interpretation and limits

CO can increase with incomplete oxidation; high local flame temperatures favor thermal NOx formation. The archived turbine-inlet measurement is a proxy for combustion conditions, not a direct flame-temperature measurement. Associations in regression outputs, Pearson correlations and importance scores do not establish causal effects or operating recommendations.

- Data comes from one historical turbine context. No prospective external plant validation has been performed.
- Exact time intervals and operating gaps cannot be verified from the released rows.
- Earlier measured emissions materially change the information available to the history-assisted model.
- Extrapolation flags are warnings, not uncertainty intervals or guarantees of joint physical feasibility.
- Feature-group permutation analysis and XGBoost split gain are model diagnostics, not causal attribution.
- Errors and performance can change with operating conditions, equipment, measurement quality and time.

**Intended use:** undergraduate engineering research, interactive exploration, comparative ML evaluation and instructional demonstrations.

**Not intended:** plant optimization/control, replacing certified emissions instruments, safety-critical decisions, or regulatory compliance.

## 6. Reproducing and inspecting

Use the [installation instructions](../README.md#run-locally) and the included model files for inference. The pinned numerical dependencies and bounded UI package versions live in [requirements.txt](../requirements.txt).

```bash
# Refit Linear Regression and XGBoost:
python fit_compare.py

# Refit selected monitoring models using archived trial results:
python train_monitoring.py
```

The second command reads [target70_evaluation.csv](../target70_evaluation.csv), selects candidates by earlier validation years and checks the returned 2015 R² against the archived values. To regenerate the rolling history experiment itself, `python target70.py` produces that CSV; this is an offline experiment and can take time. Training writes model and result artifacts, so reproduce in a separate clone and retain the committed reference outputs. The earlier release notes are [archived in Git](https://github.com/hanzala-chaudary/TurbineIQ/blob/b86416e83529505d64fb7be65bb21ac86223a21a/README.md); older scripts and scores are not the current deployed comparison.

## Acknowledgments

Project authors: Hanzala Chaudary and Khizar Hayat, UET Lahore, Chemical Engineering. The original UCI dataset should be cited separately using its DOI: [10.24432/C5WC95](https://doi.org/10.24432/C5WC95).
