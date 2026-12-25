# TurbineIQ

**Data-driven gas turbine emissions estimation and engineering analytics**

A Chemical Engineering student project from the University of Engineering and Technology (UET), Lahore. TurbineIQ compares machine learning models for estimating carbon monoxide (CO) and nitrogen oxides (NOx) concentrations from historical gas turbine operating data, with an interactive Streamlit interface for engineering exploration.

[**Engineering demo**](https://turbineiq.streamlit.app/) · [**Academic demo**](https://turbineiq-academic.streamlit.app/) · [Research notes & model card](docs/RESEARCH_NOTES.md) · [Dataset (UCI)](https://doi.org/10.24432/C5WC95)

`v11.0` · Python 3.13 · Streamlit · scikit-learn · XGBoost

> **Research and education only.** This is a university prototype, not a validated continuous emissions monitoring system. Do not use it for plant control, safety-critical decisions or regulatory compliance.

## Project at a glance

| Scope | Details |
|---|---|
| Problem | Estimate CO and NOx concentrations in mg/m³ |
| Data | 36,733 hourly-aggregated observations, 2011–2015 |
| Inputs | Nine operating measurements; optional measured history for the selected model |
| Method | Linear Regression, XGBoost and History-Assisted Histogram Gradient Boosting |
| Deployment | Two public Streamlit editions using the same modeling workflow |

The academic and engineering editions share the same prediction and evaluation logic. They provide interactive operating inputs, historical examples, CSV uploads, model comparison, error diagnostics and exportable results.

## How it works

```mermaid
flowchart LR
    D["UCI gas turbine data<br/>2011–2015"] --> V["Annual rolling validation<br/>2012–2014"]
    V --> F["Fitted model artifacts"]
    F --> L["Linear Regression"]
    F --> X["XGBoost"]
    F --> H["History-assisted HGB"]
    S["Nine current measurements"] --> L
    S --> X
    S --> H
    P["24 previous records<br/>sensors + measured emissions"] --> H
    L --> O["CO and NOx estimates<br/>mg/m³"]
    X --> O
    H --> O
    O --> U["Streamlit comparison<br/>diagnostics and CSV exports"]
```

## Model comparison

Retrospective evaluation on the **same 7,360 eligible 2015 observations** after the first 24 records provide initial history.

| Model / benchmark | Information available at inference | CO R² | NOx R² |
|---|---|---:|---:|
| Linear Regression (baseline) | Nine current measurements | 0.3235 | 0.2449 |
| XGBoost (tested) | Nine current measurements and derived features | 0.4808 | 0.3391 |
| Previous reading (persistence) | Last measured emission | 0.3394 | 0.7595 |
| History-assisted HGB (selected for monitoring) | Current measurements + 24 earlier sensor/emission records | **0.7071** | **0.8884** |

The selected history-assisted model has a retrospective RMSE of **1.2090 mg/m³ (CO)** and **3.6773 mg/m³ (NOx)**. Its MAE is 0.4996 and 2.2172 mg/m³, respectively.

**Interpretation matters:** the history-assisted model receives earlier measured emissions, unlike the sensor-only models. The persistence benchmark helps distinguish predictive improvement from simple temporal persistence. 2015 was previously inspected; these are retrospective results, not an untouched independent holdout or proof of future performance.

## Try the application

1. Open either [live edition](https://turbineiq.streamlit.app/).
2. In **Home**, explore the historical data and Pearson correlation matrix.
3. In **Prediction**, choose the appropriate mode:
   - **2015 demo:** choose a historical operating preset paired with its preceding 24 records; sliders change the current point only.
   - **Upload history:** upload exactly 24 earlier records, oldest first, with all nine measurements plus measured CO and NOX; the example CSV includes sequence numbers 1–24. Enter the current sensors using the sliders.
   - **Sensors only:** use Linear Regression and XGBoost without measured history.
   - **Batch:** upload a CSV of current operating measurements for the two sensor-only models (up to 50,000 rows).
4. In **Results**, compare retrospective metrics, observed versus predicted values, residuals and feature diagnostics.

The app checks new inputs for physical validity and flags negative estimates and out-of-training-range values separately. Negative estimates are retained in exports for diagnosis, not treated as valid concentrations. Individual feature limits do not establish joint operating feasibility.

## Run locally

The documented environment is Python 3.13 on Linux. Pretrained models are included; retraining is not required for the application.

```bash
git clone https://github.com/hanzala-chaudary/TurbineIQ.git
cd TurbineIQ
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Launch either edition and open the local URL printed by Streamlit:

```bash
streamlit run app.py          # Engineering
# or
streamlit run academic.py     # Academic
```

On Windows, activate with `.venv\Scripts\activate` and replace `xgboost-cpu` with `xgboost` at the same pinned version in a local copy of `requirements.txt` if needed.

For research reproduction, run `python fit_compare.py` and `python train_monitoring.py`. These commands overwrite the corresponding fitted artifacts, so use a separate working copy when comparing results. The monitoring training script selects settings from archived rolling experiments and checks the reported retrospective R². See the [research notes](docs/RESEARCH_NOTES.md) for methodology and caveats.

## Repository guide

| Path | Role |
|---|---|
| [`app.py`](app.py), [`academic.py`](academic.py) | Engineering and academic entry points |
| [`monitoring_dashboard.py`](monitoring_dashboard.py) | Shared Streamlit interface, model inference, evaluation and visualization |
| [`monitoring.py`](monitoring.py) | History features and window inference |
| [`operating_checks.py`](operating_checks.py) | New measurement and CSV validation, range flags |
| [`fit_compare.py`](fit_compare.py), [`train_monitoring.py`](train_monitoring.py) | Fit the sensor-only and history-assisted models |
| [`models/`](models/) | Fitted artifacts and comparison settings |
| [`monitoring_report.json`](monitoring_report.json), [`target70_evaluation.csv`](target70_evaluation.csv) | Selected model metrics and archived annual evaluation |
| [`dataset.zip`](dataset.zip), [`improve.py`](improve.py) | Original dataset archive and data loading / shared scoring |
| [`stage2_results/`](stage2_results/), [earlier project notes](https://github.com/hanzala-chaudary/TurbineIQ/blob/b86416e83529505d64fb7be65bb21ac86223a21a/README.md) | Previous experiments and superseded release history |

## Dataset, authors and citation

**Project team:** Hanzala Chaudary and Khizar Hayat — Chemical Engineering, UET Lahore.

The source data is the *Gas Turbine CO and NOx Emission Data Set* (2019), UCI Machine Learning Repository. [DOI: 10.24432/C5WC95](https://doi.org/10.24432/C5WC95). The dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); this attribution does not designate a license for the project code.

For academic reference, cite the project using [`CITATION.cff`](CITATION.cff) and cite the original dataset separately. This software is a student project, not a peer-reviewed publication.

---

[Engineering demo](https://turbineiq.streamlit.app/) · [Academic demo](https://turbineiq-academic.streamlit.app/) · [Research notes](docs/RESEARCH_NOTES.md)
