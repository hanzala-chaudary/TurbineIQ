"""TurbineIQ model research: chronological comparison; 2015 is retrospective."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from improve import F, features, load, score

ROOT=Path(__file__).resolve().parent
def advanced(x):
    z=features(x,True)
    # Kelvin, mbar and bar consistently converted for the derived ratios.
    tk=x.AT+273.15
    vapor=6.112*np.exp(17.67*x.AT/(x.AT+243.5))*x.AH.clip(0,100)/100
    z['humidity_ratio']=0.622*vapor/(x.AP-vapor)
    z['moist_air_density']=(x.AP-vapor)*100/(287.05*tk)+vapor*100/(461.5*tk)
    z['compression_work_proxy']=tk*(z.pressure_ratio**(2/7)-1)
    z['temperature_ratio']=(x.TAT+273.15)/(x.TIT+273.15)
    z['yield_per_pressure']=x.TEY/x.CDP
    z['exhaust_to_ambient_ratio']=x.GTEP/x.AP
    return z

def make(name):
    if name=='Ridge': return make_pipeline(StandardScaler(),Ridge(alpha=10))
    if name=='ExtraTrees': return ExtraTreesRegressor(n_estimators=70,min_samples_leaf=12,n_jobs=2,random_state=42)
    if name=='HGB-small': return HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=8,l2_regularization=10,random_state=42)
    if name=='HGB-large': return HistGradientBoostingRegressor(max_iter=220,max_leaf_nodes=31,l2_regularization=5,random_state=42)
    return HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,l2_regularization=5,random_state=42)

def candidate_specs(t):
    base='legacy'
    rows=[('baseline','HGB',base,'all','none')]
    for fx in ['legacy','physics']:
        for mdl in ['HGB','HGB-small','HGB-large','ExtraTrees','Ridge']:
            for policy in ['all','last','two','decay']:
                if mdl=='ExtraTrees' and policy=='decay': continue
                for cal in ['none','recent','centered']:
                    if mdl=='ExtraTrees' and cal=='centered': continue
                    if cal=='recent' and policy=='last': continue
                    if fx=='legacy' and mdl=='HGB' and policy=='all' and cal=='none': continue
                    if mdl=='HGB-large' and (policy!='all' or cal!='none'): continue
                    if mdl=='ExtraTrees' and policy not in ['all','last']: continue
                    if mdl=='Ridge' and policy=='decay': continue
                    if cal=='centered' and policy!='all': continue
                    rows.append(('|'.join([mdl,fx,policy,cal]),mdl,fx,policy,cal))
    return rows

def fit_predict(a,b,t,spec,return_model=False):
    key,model,fx,policy,cal=spec
    if policy=='last': a=a[a.year==a.year.max()]
    if policy=='two': a=a[a.year>=a.year.max()-1]
    transform=advanced if fx=='physics' else lambda x:features(x,t=='CO')
    xa=transform(a); xb=transform(b)
    m=make(model)
    yy=a[t].copy()
    if cal=='centered': yy=yy-a.groupby('year')[t].transform('mean')
    kw={}
    if policy=='decay': kw['sample_weight']=0.4**(a.year.max()-a.year)
    m.fit(xa,yy,**kw)
    offset=0.
    if cal in ('recent','centered'):
        aa=a.year==a.year.max()
        offset=float((a.loc[aa,t]-m.predict(xa.loc[aa])).mean())
    p=m.predict(xb)+offset
    if return_model: return m,offset,p
    return p

def main():
    d=load(); rows=[]
    with threadpool_limits(limits=2):
        for t in ['CO','NOX']:
            specs=candidate_specs(t)
            for idx,s in enumerate(specs):
                for y in [2012,2013,2014]:
                    a=d[d.year<y]; b=d[d.year==y]
                    p=fit_predict(a,b,t,s)
                    rows.append(dict(target=t,candidate=s[0],year=y,**score(b[t],p)))
                if idx%10==0: print(t,idx,len(specs),flush=True)
            out=pd.DataFrame(rows)
            out.to_csv(ROOT/'accuracy_validation.csv',index=False)
            r=out[out.target==t].groupby('candidate').RMSE.mean().sort_values()
            print(t,r.head(10).to_string(),flush=True)
            # Only the validation winner and original baseline are evaluated on 2015.
            a=d[d.year<2015]; b=d[d.year==2015]
            for s in [specs[0], next(s for s in specs if s[0]==r.index[0])]:
                p=fit_predict(a,b,t,s)
                rows.append(dict(target=t,candidate=s[0],year=2015,**score(b[t],p)))
                print('2015',t,s[0],score(b[t],p),flush=True)
            pd.DataFrame(rows).to_csv(ROOT/'accuracy_validation.csv',index=False)
if __name__=='__main__': main()
