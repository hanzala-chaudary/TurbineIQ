"""Reproduce the selected history-assisted model and aggregate retrospective scores."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from improve import load,score,F
from monitoring import history_features
ROOT=Path(__file__).resolve().parent
def main():
    d=load();x=history_features(d);mask=d.groupby('year').cumcount()>=24
    d=d[mask];x=x[mask]
    r=pd.read_csv(ROOT/'target70_evaluation.csv'); report={}
    with threadpool_limits(limits=2):
        for t in ['CO','NOX']:
            v=r[(r.target==t)&(r.feature_set=='emissions_history')&(r.year<2015)].groupby(['policy','leaves']).RMSE.mean().sort_values()
            policy,leaves=v.index[0];a=(d.year<2015)&((d.year==2014) if policy=='last' else True);b=d.year==2015
            m=HistGradientBoostingRegressor(max_iter=160,max_leaf_nodes=int(leaves),l2_regularization=5,random_state=42).fit(x.loc[a],d.loc[a,t])
            p=m.predict(x.loc[b]);metrics=score(d.loc[b,t],p)
            old=r[(r.target==t)&(r.feature_set=='emissions_history')&(r.policy==policy)&(r.leaves==leaves)&(r.year==2015)].iloc[0]
            assert abs(metrics['R2']-old.R2)<1e-10
            report[t]={'metrics':metrics,'validation_RMSE':float(v.iloc[0]),'policy':policy,'leaves':int(leaves),'n_test':int(b.sum()),'feature_min':x.loc[a].min().to_dict(),'feature_max':x.loc[a].max().to_dict()}
            joblib.dump(m,ROOT/'models'/f'{t}_monitor.joblib',compress=3)
    (ROOT/'monitoring_report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
