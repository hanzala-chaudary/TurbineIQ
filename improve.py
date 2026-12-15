from pathlib import Path
import zipfile, json
import pandas as pd, numpy as np, joblib
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
F=['AT','AP','AH','AFDP','GTEP','TIT','TAT','TEY','CDP']
def load():
    with zipfile.ZipFile(ROOT/'dataset.zip') as z:
        return pd.concat([pd.read_csv(z.open(f'gt_{y}.csv')).assign(year=y) for y in range(2011,2016)],ignore_index=True)
def features(d,engineered):
    x=d[F].copy()
    if engineered:
        x['pressure_ratio']=x.CDP/(x.AP/1000)
        x['temperature_drop']=x.TIT-x.TAT
        x['ambient_density_proxy']=x.AP/(x.AT+273.15)
    return x
def score(y,p):
    return dict(RMSE=float(mean_squared_error(y,p)**.5),MAE=float(mean_absolute_error(y,p)),R2=float(r2_score(y,p)),bias=float(np.mean(p-y)))
def main():
    d=load(); rows=[]; winners={}; (ROOT/'models').mkdir(exist_ok=True)
    # Retrospective rolling-origin evaluation; 2015 already inspected in Stage 2.
    for t in ['CO','NOX']:
        candidates=[('Ridge',False,lambda:Ridge(alpha=10)),('Boosting',False,lambda:HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,l2_regularization=5,random_state=42)),('Engineered boosting',True,lambda:HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,l2_regularization=5,random_state=42)),('Extra trees',True,lambda:ExtraTreesRegressor(n_estimators=60,min_samples_leaf=15,n_jobs=2,random_state=42))]
        for name,eng,make in candidates:
            for y in [2012,2013,2014,2015]:
                a=d[d.year<y]; b=d[d.year==y]; m=make_pipeline(StandardScaler(),make()) if name=='Ridge' else make(); m.fit(features(a,eng),a[t]); p=m.predict(features(b,eng)); rows.append(dict(target=t,model=name,year=y,**score(b[t],p)))
            print(t,name,flush=True)
        r=pd.DataFrame(rows); s=r[(r.target==t)&(r.year<=2014)].groupby('model').RMSE.mean(); name=s.idxmin(); _,eng,make=next(c for c in candidates if c[0]==name); a=d[d.year<=2014]; b=d[d.year==2015]; m=make_pipeline(StandardScaler(),make()) if name=='Ridge' else make(); m.fit(features(a,eng),a[t]); p=m.predict(features(b,eng)); joblib.dump(m,ROOT/'models'/f'{t}.joblib'); np.testing.assert_allclose(joblib.load(ROOT/'models'/f'{t}.joblib').predict(features(b.iloc[:10],eng)),p[:10]); winners[t]={'model':name,'engineered':eng,'2015':score(b[t],p),'validation_RMSE':float(s[name])}
        b[['year',t]].assign(predicted=p).to_csv(ROOT/f'{t}_2015_predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(ROOT/'rolling_results.csv',index=False); (ROOT/'model_summary.json').write_text(json.dumps(winners,indent=2)); print(json.dumps(winners,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=2): main()
