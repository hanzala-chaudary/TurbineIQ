"""Explore causal historical context, not current pollutant leakage.
Within-year chronological order verified from UCI data description.
Previous record is not necessarily exactly one hour before current record.
"""
import numpy as np,pandas as pd
from accuracy_upgrade import advanced
from improve import load,F,score
from sklearn.ensemble import HistGradientBoostingRegressor,ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from pathlib import Path
ROOT=Path(__file__).resolve().parent
d=load()
X=advanced(d)
sensor=X.copy()
for f in F:
    g=d.groupby('year')[f]
    for lag in [1,2,4]:
        prev=g.shift(lag)
        sensor[f+'_lag'+str(lag)]=prev
        if lag==1:sensor[f+'_change']=d[f]-prev
    sensor[f+'_mean4']=g.transform(lambda a:a.shift().rolling(4,min_periods=1).mean())
history=sensor.copy()
for t in ['CO','NOX']:
    g=d.groupby('year')[t]
    for lag in [1,2,3,4,6,12]:
        history[t+'_lag'+str(lag)]=g.shift(lag)
    for w in [3,6,12,24]:
        history[t+'_mean'+str(w)]=g.transform(lambda a:a.shift().rolling(w,min_periods=1).mean())
        history[t+'_median'+str(w)]=g.transform(lambda a:a.shift().rolling(w,min_periods=1).median())
# Restrict evaluation to same rows for comparable configurations.
mask=d.groupby('year').cumcount()>=24
d=d.loc[mask]
Xs={'static':X.loc[mask], 'sensor_history':sensor.loc[mask], 'emissions_history':history.loc[mask]}
def run():
 rows=[]
 with threadpool_limits(limits=2):
    for t in ['CO','NOX']:
      configs=[(fx,policy,leaves) for fx in Xs for policy in ['all','last'] for leaves in [15,63]]
      for fx,policy,leaves in configs:
        for y in [2012,2013,2014,2015]:
            a=(d.year<y)&((d.year==y-1) if policy=='last' else True)
            b=d.year==y
            model=HistGradientBoostingRegressor(max_iter=160,max_leaf_nodes=leaves,l2_regularization=5,random_state=42)
            model.fit(Xs[fx].loc[a],d.loc[a,t])
            p=model.predict(Xs[fx].loc[b])
            rows.append(dict(target=t,feature_set=fx,policy=policy,leaves=leaves,year=y,**score(d.loc[b,t],p)))
        print(t,fx,policy,leaves,rows[-1]['R2'],flush=True)
        pd.DataFrame(rows).to_csv(ROOT/'target70_evaluation.csv',index=False)
if __name__=='__main__':run()
