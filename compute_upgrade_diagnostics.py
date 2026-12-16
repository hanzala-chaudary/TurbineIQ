from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import joblib
from improve import F,load,score
from upgrade_runtime import predict_bundle
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
def main():
 d=load(); b=d[d.year==2015]; report=json.loads((ROOT/'accuracy_report.json').read_text())
 with threadpool_limits(limits=2):
  for t in ['CO','NOX']:
   bundle=joblib.load(ROOT/'models'/f'{t}_upgrade.joblib')
   p=predict_bundle(bundle,b,t); base=score(b[t],p)
   assert abs(base['RMSE']-report[t]['candidate_2015']['RMSE'])<1e-10
   errors=abs(p-b[t]); report[t]['historical_abs_error_p90']=float(np.quantile(errors,.9))
   edges=np.arange(-30,33,3) if t=='NOX' else np.arange(-10,12,1)
   c,ed=np.histogram(np.clip(b[t]-p,edges[0]+1e-9,edges[-1]-1e-9),bins=edges)
   report[t]['residual_histogram']={'counts':c.tolist(),'edges':ed.tolist()}
   rng=np.random.default_rng(42); rows=[]
   for f in F:
    vals=[]
    for _ in range(5):
     x=b[F].copy();x[f]=rng.permutation(x[f].to_numpy());vals.append(score(b[t],predict_bundle(bundle,x,t))['RMSE']-base['RMSE'])
    rows.append(dict(variable=f,rmse_increase=float(np.mean(vals)),repeat_sd=float(np.std(vals,ddof=1))))
   report[t]['importance']=rows
   report[t]['model_sha256']=hashlib.sha256((ROOT/'models'/f'{t}_upgrade.joblib').read_bytes()).hexdigest()
 (ROOT/'accuracy_report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__': main()
