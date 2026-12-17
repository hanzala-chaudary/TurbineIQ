# TurbineIQ v11.0

[Academic](https://turbineiq-academic.streamlit.app/) · [Engineering](https://turbineiq.streamlit.app/) · [UCI data](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set) · [Earlier releases and research](https://github.com/hanzala-chaudary/TurbineIQ/blob/b86416e83529505d64fb7be65bb21ac86223a21a/README.md)

Estimate CO and NOx in mg/m³ from nine gas turbine measurements. This university prototype is unsuitable for plant control or compliance decisions.

## Prediction

- **2015 demo** pairs the preset with its preceding 24 records. Sliders change the current point only.
- **Upload history** uses 24 earlier measurements. Use the example CSV, with sequence 1 through 24 from oldest to newest, nine sensors, CO and NOX. Sequence checks cannot verify actual chronology. Enter current sensors using the sliders.
- **Sensors only** and **batch** use Linear Regression and XGBoost. Batch accepts up to 50,000 rows. Invalid physical inputs stop prediction. Exports retain negative estimates for diagnosis and flag them separately from extrapolation. Individual feature ranges do not ensure joint feasibility.

## Retrospective monitoring

All models use the same 7,360 records in 2015 after the initial 24. Only history-assisted histogram gradient boosting (HGB) uses earlier measured emissions. The previous reading is a persistence benchmark. History requires continuously available measurements. Unknown gaps mean 24 observations may span more than a day.

| Model | CO R² | NOx R² |
|---|---:|---:|
| Linear Regression | 0.3235 | 0.2449 |
| XGBoost | 0.4808 | 0.3391 |
| Previous reading | 0.3394 | 0.7595 |
| History-assisted HGB | 0.7071 | 0.8884 |

2015 was previously inspected. Annual validation uses earlier years. HGB uses internal random early stopping within training. Models use 2011–2014 except NOx XGBoost, fitted on 2014. The 478 archived humidity readings over 100% are retained in development data for reproducibility. All 2015 humidity values are within 0–100%. New uploads must respect this interval.

## Run locally

Use Python 3.13 on Linux. Install with `python -m pip install -r requirements.txt`, then launch `streamlit run academic.py` or `streamlit run app.py`. Windows users can substitute xgboost for xgboost-cpu at the pinned version. Models are included. To reproduce them run `python fit_compare.py` and `python train_monitoring.py`. The latter uses the archived rolling trial results and checks the reported R² values.
