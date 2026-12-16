"""Optional history-assisted monitoring view shared by both TurbineIQ editions."""
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from monitoring import ROOT,F,TARGETS,predict_window
@st.cache_resource
def monitoring_resources():
    report=json.loads((ROOT/'monitoring_report.json').read_text())
    models={t:joblib.load(ROOT/'models'/f'{t}_monitor.joblib') for t in TARGETS}
    return models,report

def show_monitoring(d):
    st.header('History-assisted emissions monitoring')
    st.write('Estimate the current CO and NOx values using the nine current operating measurements and 24 previous sequential records, including their measured CO and NOx. The current emissions are never used as model inputs.')
    st.info('Use this only when recent measured emissions are available. The ordinary Prediction workspace remains the sensor-only model. Records must be in chronological order; timestamps and exact elapsed time were unavailable in the source dataset.')
    models,r=monitoring_resources()
    a,b=st.columns(2)
    for col,t in zip([a,b],TARGETS):
        m=r[t]['metrics'];col.metric(t.replace('NOX','NOx')+' — retrospective R²',f"{m['R2']:.4f}");col.caption(f"RMSE {m['RMSE']:.3f} mg/m³")
    st.caption('2015 retrospective one-step evaluation, 7,360 observations after the 24-record warm-up. Models trained on 2011–2014; hyperparameters selected on 2012–2014 rolling annual validation. Previously measured emissions were available before each estimate. This is not a fresh independent test, a multi-step forecast, or the nine-sensor model.')
    st.write('CO performance varied by year; R² above 0.70 is not guaranteed for new operating regimes.')
    mode=st.radio('Input source',['Historical example','Upload sequential records'],horizontal=True,key='monitor_source')
    if mode=='Historical example':
        a=d[d.year==2015].reset_index(drop=True)
        valid=a.AH.between(0,100).rolling(25).sum()==25
        ends=np.flatnonzero(valid.to_numpy())
        if not len(ends):st.error('No valid historical example available.');return
        end=int(ends[len(ends)//2])
        x=a.loc[end-24:end,F+TARGETS].copy().reset_index(drop=True)
        x.loc[24,TARGETS]=np.nan
        st.caption('Example: 24 earlier measured records and one current sensor observation from 2015. The current measured pollutant values are withheld.')
        st.dataframe(x,hide_index=True)
    else:
        template=pd.DataFrame(np.nan,index=range(25),columns=F+TARGETS)
        template.insert(0,'record_type',['previous']*24+['current'])
        st.download_button('Download 25-record CSV template',template.to_csv(index=False),'monitoring_input_template.csv','text/csv')
        st.caption('Fill all 9 sensor columns in every row. CO and NOX are mandatory for the first 24 rows and should be blank in the current row. Use consecutive observations from a consistent operating sequence.')
        f=st.file_uploader('Upload monitoring CSV',type='csv',key='monitor_csv')
        if not f:return
        try:x=pd.read_csv(f)
        except Exception:st.error('Could not read CSV.');return
    try:
        pred,outside=predict_window(x,models,r)
        if outside:
            st.warning('Some derived features or measurements are outside observed model training ranges. Estimates may be unreliable.')
            if not st.checkbox('Show research estimate despite out-of-range inputs',key='monitor_ack'):return
        for col,t in zip(st.columns(2),TARGETS):
            col.metric('Estimated '+t.replace('NOX','NOx'),f'{pred[t]:.3f} mg/m³')
        st.caption('One-step estimate only. Do not use for emissions compliance or plant control.')
    except ValueError as e:st.error(str(e))
