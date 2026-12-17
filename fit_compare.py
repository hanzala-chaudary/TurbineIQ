"""Fit comparison models offline. Select XGBoost by annual validation RMSE."""
import json
import numpy as np
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from improve import ROOT, F, features, load

def inputs(d, extra):
    x = features(d, extra)
    if extra:
        x['specific_yield'] = x.TEY / x.CDP
        x['work_proxy'] = (x.AT + 273.15) * (x.pressure_ratio ** .286 - 1)
        x['moisture_proxy'] = x.AH * np.exp(17.625*x.AT/(243.04+x.AT)) / x.AP
    return x

def model(depth, rate, trees, window, extra):
    return XGBRegressor(max_depth=depth, learning_rate=rate, n_estimators=trees,
                        min_child_weight=18, reg_lambda=8, subsample=.88,
                        colsample_bytree=.9, tree_method='hist', n_jobs=2, random_state=42)

def main():
    d = load().query('year < 2015')
    folder = ROOT / 'models'
    folder.mkdir(exist_ok=True)
    report = {}
    for t in ['CO','NOX']:
        linear = LinearRegression().fit(d[F],d[t])
        trials = []
        for depth,rate,trees in [(3,.08,110),(5,.06,140),(7,.07,100),(4,.04,250)]:
            for window in [1,4]:
                for extra in [False,True]:
                    params = [depth,rate,trees,window,extra]
                    x = inputs(d,extra)
                    errors = []
                    for year in [2012,2013,2014]:
                        train = d.year.between(year-window,year-1)
                        valid = d.year == year
                        fit = model(*params).fit(x[train],d.loc[train,t])
                        errors.append(float(np.mean((fit.predict(x[valid])-d.loc[valid,t])**2)**.5))
                    trials.append(dict(params=params,rmse=errors,mean=float(np.mean(errors))))
        best = min(trials,key=lambda r:r['mean'])['params']
        train = d[d.year>=2015-best[3]]
        fit = model(*best).fit(inputs(train,best[4]),train[t])
        fit.save_model(folder/f'{t}_compare.ubj')
        report[t] = dict(coef=linear.coef_.tolist(),intercept=float(linear.intercept_),best=best,trials=trials)
        print(t,best,flush=True)
    (folder/'compare.json').write_text(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
