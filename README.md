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
Create a GitHub repository and upload the extracted files (not the ZIP, not .venv). At https://share.streamlit.io/ create an app from that repository, select app.py, and select Python 3.13 in advanced settings if available. Deploy and copy the public URL. Verify it in a private browser window. Hosting is not yet performed.

## Files
app.py: dashboard; engine.py: validation and inference; improve.py: rolling model experiments; models/: fitted Stage 3 models; stage2_results/: original evaluation; rolling_results.csv: retrospective results; dataset.zip: original UCI dataset. Run improve.py only if retraining is needed. Do not run train.py in this folder: the original Stage 2 pipeline is distributed separately.

## Scientific limitations
The 2015 evaluation is retrospective, not an untouched holdout. NOx model R2 is 0.0352. CO model R2 is 0.4367. Range checks do not guarantee joint physical feasibility. Historical scenario ranking is not a plant operating recommendation. Feature importance shown is from Stage 2. Source: https://doi.org/10.24432/C5WC95.

## Verification
Backend inference and syntax checked in Python 3.13.5. Streamlit could not be installed in the build environment because network access failed; UI execution and public deployment must be verified locally.
