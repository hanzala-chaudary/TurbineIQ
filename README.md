# TurbineIQ v10.0

[Academic](https://turbineiq-academic.streamlit.app/) · [Engineering](https://turbineiq.streamlit.app/)

Compare Linear Regression (base), XGBoost (tested) and History-Assisted Histogram Gradient Boosting Regressor (selected). The 2015 demo pairs each preset with 24 preceding records. For custom monitoring, upload exactly 24 rows in chronological order with all nine sensors and measured CO and NOX. Enter the current sensors with sliders. Sensors-only and batch modes provide the two sensor models. Results use the same 7,360 eligible records after warm-up.

Use Python 3.13 on Linux with `python -m pip install -r requirements.txt`, then `streamlit run academic.py` or `streamlit run app.py`. Windows users can replace xgboost-cpu with xgboost at the same version. No training is needed. To refit the linear and XGBoost artifacts run `python fit_compare.py`. Refit the monitoring models with `python train_monitoring.py`.

Each XGBoost candidate is validated on 2012, 2013 and 2014 using only earlier years. The settings in models/compare.json are depth, learning rate, tree count, training window in years and engineered-feature flag. CO uses four years and NOx uses one. The 2015 comparison is retrospective and includes differences in training window. Only the selected model uses previous emissions. Its retrospective R² is 0.7071 for CO and 0.8884 for NOx. Research only.

## Previous releases and research archive

The following notes describe earlier versions, including the superseded deployment and separate monitoring experiments.

# TurbineIQ | Stage 3

UET Lahore, Chemical Engineering. Hanzala Chaudary (2023-CH-231), Khizar Hayat (2023-CH-207).

## Windows setup
Extract the archive, open its folder in File Explorer, type `cmd` in the address bar and press Enter. Run:

```bat
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```
Open the local URL printed in the terminal. No retraining is required.

## Public deployment
Create a GitHub repository and upload the extracted files (not the ZIP, not .venv). At https://share.streamlit.io/ create an app from that repository, select app.py, and select Python 3.13 in advanced settings if available. Deploy and copy the public URL. Verify it in a private browser window. Hosted editions: https://turbineiq-academic.streamlit.app/ and https://turbineiq.streamlit.app/.

## Files
app.py: dashboard; engine.py: validation and inference; improve.py: rolling model experiments; models/: fitted Stage 3 models; stage2_results/: original evaluation; rolling_results.csv: retrospective results; dataset.zip: original UCI dataset. Run improve.py only if retraining is needed. Do not run train.py in this folder: the original Stage 2 pipeline is distributed separately.

## Scientific limitations
The 2015 evaluation is retrospective, not an untouched holdout. Original NOx R² was 0.0352 and CO R² was 0.4367. Upgraded NOx R² is 0.3119 (RMSE 9.2341 mg/m³) and CO R² is 0.4494 (RMSE 1.6583 mg/m³). Range checks do not guarantee joint physical feasibility. Historical scenario ranking is not a plant operating recommendation. Feature importance shown is from Stage 2. Source: https://doi.org/10.24432/C5WC95.

## Verification
Backend inference and syntax checked in Python 3.13.5. Streamlit could not be installed in the build environment because network access failed; UI execution and public deployment must be verified locally.

## Accuracy upgrade
59 model configurations per pollutant, evaluated on 2012–2014 annual rolling folds. CO uses a 50:50 boosting ensemble, NOx physics-informed boosting fitted on 2014 only. 2015 was already inspected and is not a fresh holdout. Reproduce using `python accuracy_upgrade.py`, `python ensemble_upgrade.py`, `python select_upgrade.py`, then `python compute_upgrade_diagnostics.py`. Original models are preserved in models/. New joblib bundles, aggregate validation results and diagnostics are included. Row-level upgraded diagnostic predictions are generated locally by the research pipeline, not committed. Historical 90th-percentile absolute errors are descriptions, not prospective prediction intervals. No new dataset is used.

## Experimental history-assisted monitoring (not yet deployed)
The new research mode uses 24 earlier sequential records including previously measured CO and NOx, plus the current nine sensor inputs. It excludes current target values. UCI documents chronological row order, but exact timestamps are unavailable. Validation winners trained on 2011–2014 yield retrospective 2015 R² of 0.7071 (CO) and 0.8884 (NOx), RMSE of 1.2090 and 3.6773 mg/m³, respectively, over 7,360 records after warm-up. These are not comparable to a sensor-only model without qualification and are not an independent holdout. Research scripts and aggregate evaluation are provided; the live sensor-only app is unchanged while fitted monitoring artifacts await approval for publishing.
