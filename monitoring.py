"""History-assisted emissions inference. Only current sensors and earlier readings."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from improve import F
from accuracy_upgrade import advanced
ROOT=Path(__file__).resolve().parent
TARGETS=['CO','NOX']
def history_features(d):
    z=advanced(d)
    for f in F:
        g=d.groupby('year')[f]
        for lag in [1,2,4]:
            prior=g.shift(lag)
            z[f+'_lag'+str(lag)]=prior
            if lag==1:z[f+'_change']=d[f]-prior
        z[f+'_mean4']=g.transform(lambda a:a.shift().rolling(4,min_periods=1).mean())
    for t in TARGETS:
        g=d.groupby('year')[t]
        for lag in [1,2,3,4,6,12]:
            z[t+'_lag'+str(lag)]=g.shift(lag)
        for w in [3,6,12,24]:
            z[t+'_mean'+str(w)]=g.transform(lambda a:a.shift().rolling(w,min_periods=1).mean())
            z[t+'_median'+str(w)]=g.transform(lambda a:a.shift().rolling(w,min_periods=1).median())
    return z
def validate_window(frame):
    if len(frame)!=25: raise ValueError('Provide exactly 24 previous observations plus one current sensor row.')
    missing=[f for f in F+TARGETS if f not in frame]
    if missing: raise ValueError('Missing columns: '+', '.join(missing))
    x=frame[F+TARGETS].copy().reset_index(drop=True)
    # The current pollutant values are excluded regardless of content.
    x.loc[24,TARGETS]=np.nan
    try: x=x.apply(pd.to_numeric,errors='raise')
    except (TypeError,ValueError): raise ValueError('All required sensor and earlier emission values must be numeric.') from None
    if not np.isfinite(x[F]).all().all() or not np.isfinite(x.loc[:23,TARGETS]).all().all(): raise ValueError('Missing or nonfinite values in the required inputs.')
    if not x.AH.between(0,100).all() or (x[['AP','CDP','GTEP']]<=0).any().any() or (x[['AT','TIT','TAT']]<=-273.15).any().any(): raise ValueError('Invalid physical sensor input.')
    if (x.loc[:23,TARGETS]<0).any().any(): raise ValueError('Earlier emission concentrations cannot be negative.')
    return x.assign(year=0)
def predict_window(frame,models,report,per_target=False):
    x=validate_window(frame)
    features=history_features(x).iloc[[-1]]
    if not np.isfinite(features).all().all(): raise ValueError('Derived features are undefined for these measurements.')
    outside={}
    for t,model in models.items():
        lo=pd.Series(report[t]['feature_min']); hi=pd.Series(report[t]['feature_max'])
        outside[t] = bool(((features[lo.index]<lo)|(features[hi.index]>hi)).any(axis=1).iloc[0])
    return {t:float(m.predict(features)[0]) for t,m in models.items()},(outside if per_target else any(outside.values()))
