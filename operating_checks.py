"""Validation for new user measurements. Archived fitting data is kept intact."""
import csv
from io import StringIO
import numpy as np
import pandas as pd
from improve import F
from fit_compare import inputs

VERSION = 'v11.0'
TARGETS = ['CO','NOX']

def validate(x):
    checks = {
        'AH must be between 0 and 100%': ~x.AH.between(0,100),
        'AP, GTEP and CDP must be positive': (x[['AP','GTEP','CDP']]<=0).any(axis=1),
        'AFDP and TEY cannot be negative': (x[['AFDP','TEY']]<0).any(axis=1),
        'AT, TIT and TAT must exceed absolute zero': (x[['AT','TIT','TAT']]<=-273.15).any(axis=1),
        'TIT must exceed TAT during power generation': (x.TEY>0)&(x.TIT<=x.TAT),
        'CO and NOX cannot be negative': (x.filter(items=TARGETS)<0).any(axis=1),
    }
    for reason,bad in checks.items():
        if bad.any():
            raise ValueError(f'Data row {np.argmax(bad)+1} · {reason}.')
    if (x.abs()>1e12).any(axis=None):
        raise ValueError('Extreme input magnitude. Check units.')
    with np.errstate(all='ignore'):
        transformed = inputs(x,True)
    if not np.isfinite(transformed.to_numpy(dtype='float32')).all():
        raise ValueError('Cannot compute derived features. Check temperatures and pressures.')

def read_upload(raw,history=False):
    fields = F + (TARGETS if history else [])
    try:
        rows = csv.reader(StringIO(raw.decode('utf-8-sig')),strict=True)
        header = [s.strip() for s in next(rows)]
        if len(header)!=len(set(header)):
            raise ValueError('Duplicate CSV headers.')
        required = fields + (['sequence'] if history else [])
        missing = [f for f in required if f not in header]
        if missing:
            raise ValueError('Missing columns: '+', '.join(missing))
        data = []
        for row in rows:
            if len(row)!=len(header):
                raise ValueError(f'Data row {len(data)+1} has the wrong number of fields.')
            data.append(row)
            if len(data)>(24 if history else 50000):
                raise ValueError('Provide exactly 24 rows.' if history else 'Limit each batch to 50,000 rows.')
    except (csv.Error,UnicodeError,StopIteration):
        raise ValueError('Use a UTF-8 CSV file with the template header.') from None
    if history and len(data)!=24:
        raise ValueError('Provide exactly 24 previous rows.')
    if not data:
        raise ValueError('The CSV contains no measurements.')
    x = pd.DataFrame(data,columns=header)[required].apply(pd.to_numeric,errors='coerce').astype(float)
    bad = ~np.isfinite(x.values)
    if bad.any():
        i,j = np.argwhere(bad)[0]
        raise ValueError(f'Data row {i+1} · {required[j]} must be a finite number.')
    if history and not np.array_equal(x.sequence.values,np.arange(1,25)):
        raise ValueError('Sequence must run from 1 to 24 in order, without duplicates or gaps.')
    validate(x)
    return x[fields]

def limits(dev,models):
    result = {}
    for t in TARGETS:
        m = models[t][0]
        subset = dev[dev.year>=2015-m['best'][3]]
        for i,x in enumerate([dev[F],inputs(subset,m['best'][4])]):
            result[i,t] = x.min(),x.max()
    return result

def flags(frame,models,bounds):
    result = {}
    for (i,t),(lo,hi) in bounds.items():
        x = frame[F] if i==0 else inputs(frame,models[t][0]['best'][4])
        result[i,t] = ((x<lo)|(x>hi)).any(axis=1)
    return result
