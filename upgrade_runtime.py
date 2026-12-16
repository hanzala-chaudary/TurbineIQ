"""Shared runtime for the accuracy upgrade, with unchanged legacy artifacts."""
import numpy as np
import pandas as pd
from improve import features, F
from accuracy_upgrade import advanced

def predict_bundle(bundle,x,target):
    out=np.zeros(len(x))
    for part in bundle:
        xx=advanced(x) if part['feature_set']=='physics' else features(x,target=='CO')
        if not np.isfinite(xx.to_numpy()).all():
            raise ValueError('Derived thermodynamic inputs are undefined for these conditions.')
        out+=part['weight']*(part['model'].predict(xx)+part['offset'])
    return out
