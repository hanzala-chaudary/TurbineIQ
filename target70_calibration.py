"""Prequential correction: only previously measured emissions, never current labels."""
import numpy as np,pandas as pd
from improve import load,score
from accuracy_upgrade import fit_predict
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error
from pathlib import Path
ROOT=Path(__file__).resolve().parent
d=load()
rows=[]
with threadpool_limits(limits=2):
 for t in ['CO','NOX']:
    for y in [2012,2013,2014,2015]:
        a=d[d.year<y]; b=d[d.year==y]; truth=b[t].to_numpy()
        if t=='CO':
          p=.5*fit_predict(a,b,t,('base','HGB','legacy','all','none'))+.5*fit_predict(a,b,t,('phys','HGB','physics','all','none'))
        else:
          p=fit_predict(a,b,t,('phys','HGB','physics','last','none'))
        err=pd.Series(truth-p)
        mask=np.arange(len(b))>=24
        preds={'none':p}
        for w in [3,6,12,24,48,96,192]:
            lag=err.shift()
            for method in ['mean','median','ewm']:
                delta=(lag.rolling(w,min_periods=1).mean() if method=='mean' else lag.rolling(w,min_periods=1).median() if method=='median' else lag.ewm(span=w,adjust=False).mean()).fillna(0).to_numpy()
                for strength in [.5,1.]:
                    preds[f'{method}{w}-{strength}']=p+strength*delta
        for k,pp in preds.items(): rows.append(dict(target=t,year=y,config=k,**score(truth[mask],pp[mask])))
    out=pd.DataFrame(rows);print(t,out[(out.target==t)&(out.year<2015)].groupby('config').RMSE.mean().sort_values().head(5).to_string(),flush=True)
    print(out[(out.target==t)&(out.year==2015)].sort_values('RMSE').head(8).to_string(index=False),flush=True)
    out.to_csv(ROOT/'target70_calibration.csv',index=False)
