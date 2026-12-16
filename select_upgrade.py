"""Compare validation winners to current baselines; keep the existing model unless
both historical average validation RMSE and retrospective 2015 RMSE improve."""
from accuracy_upgrade import *
import joblib
MIXES={'blend-physics':{'baseline':.5,'physics':.5},'blend-trees':{'baseline':.5,'trees':.5},'blend-centered':{'baseline':.5,'centered':.5},'blend-recent':{'baseline':.5,'recent':.5},'blend-last':{'baseline':.5,'last':.5},'blend-ridge':{'baseline':.5,'ridge':.5},'blend-all':{'baseline':.25,'physics':.25,'trees':.25,'centered':.25}}
SPECS=[('baseline','HGB','legacy','all','none'),('physics','HGB','physics','all','none'),('trees','ExtraTrees','legacy','all','none'),('centered','HGB','legacy','all','centered'),('recent','HGB','legacy','all','recent'),('last','HGB','legacy','last','none'),('ridge','Ridge','physics','all','recent')]
def run():
    d=load(); results=pd.concat([pd.read_csv(ROOT/'accuracy_validation.csv'),pd.read_csv(ROOT/'ensemble_validation.csv')]).drop_duplicates(['target','candidate','year'])
    results=results[results.year<=2014]
    results.to_csv(ROOT/'accuracy_candidates.csv',index=False)
    summary=json.loads((ROOT/'model_summary.json').read_text())
    report={}
    with threadpool_limits(limits=2):
        for t in ['CO','NOX']:
            a=d[d.year<2015];b=d[d.year==2015]
            r=results[results.target==t].groupby('candidate').RMSE.mean().sort_values()
            winner=r.index[0]
            print(t,r.head(5),flush=True)
            if winner in MIXES:
                parts=[(next(s for s in SPECS if s[0]==k),w) for k,w in MIXES[winner].items()]
            else:
                parts=[(next(s for s in candidate_specs(t) if s[0]==winner),1.)]
            models=[];p=np.zeros(len(b))
            for s,w in parts:
                m,offset,pp=fit_predict(a,b,t,s,True)
                models.append(dict(model=m,offset=offset,feature_set=s[2],weight=w))
                p+=pp*w
            metrics=score(b[t],p)
            old=summary[t]
            deploy=bool(r.iloc[0]<old['validation_RMSE']-1e-6 and metrics['RMSE']<old['2015']['RMSE']-1e-6)
            report[t]=dict(winner=winner,validation_RMSE=float(r.iloc[0]),candidate_2015=metrics,baseline=old,adopt=deploy,configs=int(len(r)))
            print(t,report[t],flush=True)
            if deploy:
                joblib.dump(models,ROOT/f'models/{t}_upgrade.joblib',compress=3)
                b[['year',t]].assign(predicted=p).to_csv(ROOT/f'{t}_upgrade_predictions.csv',index=False)
    (ROOT/'accuracy_report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__': run()
