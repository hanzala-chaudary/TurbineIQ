"""Additional exploratory fixed-weight ensemble comparisons."""
from accuracy_upgrade import *
def main():
 d=load(); rows=[]
 with threadpool_limits(limits=2):
  for t in ['CO','NOX']:
   specs=[
     ('baseline','HGB','legacy','all','none'),
     ('physics','HGB','physics','all','none'),
     ('trees','ExtraTrees','legacy','all','none'),
     ('centered','HGB','legacy','all','centered'),
     ('recent','HGB','legacy','all','recent'),
     ('last','HGB','legacy','last','none'),
     ('ridge','Ridge','physics','all','recent')]
   mixes={'blend-physics':{'baseline':.5,'physics':.5},'blend-trees':{'baseline':.5,'trees':.5},'blend-centered':{'baseline':.5,'centered':.5},'blend-recent':{'baseline':.5,'recent':.5},'blend-last':{'baseline':.5,'last':.5},'blend-ridge':{'baseline':.5,'ridge':.5},'blend-all':{'baseline':.25,'physics':.25,'trees':.25,'centered':.25}}
   for y in [2012,2013,2014]:
    a=d[d.year<y];b=d[d.year==y]
    pred={s[0]:fit_predict(a,b,t,s) for s in specs}
    for k,weights in mixes.items():
     p=sum(pred[n]*w for n,w in weights.items());rows.append(dict(target=t,candidate=k,year=y,**score(b[t],p)))
   out=pd.DataFrame(rows);print(t,out[out.target==t].groupby('candidate').RMSE.mean().sort_values().to_string(),flush=True)
   out.to_csv(ROOT/'ensemble_validation.csv',index=False)
if __name__=='__main__': main()
