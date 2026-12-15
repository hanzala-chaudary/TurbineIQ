from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from improve import F, features, load
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
LABELS=dict(zip(F,['Ambient temperature (°C)','Ambient pressure (mbar)','Ambient humidity (%)','Air filter differential pressure (mbar)','Gas turbine exhaust pressure (mbar)','Turbine inlet temperature (°C)','Turbine after temperature (°C)','Turbine energy yield (MWh)','Compressor discharge pressure (bar)']))
class Engine:
    def __init__(self):
        self.data=load(); self.dev=self.data[self.data.year<=2014]; self.summary=json.loads((ROOT/'model_summary.json').read_text()); self.models={t:joblib.load(ROOT/'models'/f'{t}.joblib') for t in self.summary}; self.low=self.dev[F].min(); self.high=self.dev[F].max()
    def predict(self, frame):
        if frame.empty: raise ValueError('No input rows supplied.')
        x=frame[F].apply(pd.to_numeric,errors='raise');
        if not np.isfinite(x.to_numpy()).all(): raise ValueError('Inputs must be finite numbers.')
        if (x.AT<=-273.15).any() or (x.AP<=0).any(): raise ValueError('Invalid absolute temperature or pressure.')
        out=x.copy(); out['outside_training_range']=((x<self.low)|(x>self.high)).any(axis=1)
        with threadpool_limits(limits=2):
            for t,m in self.models.items(): out[t]=m.predict(features(x,self.summary[t]['engineered']))
        return out
