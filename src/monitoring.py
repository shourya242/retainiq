"""Compare incoming feature distributions with the original training partition."""
import numpy as np
import pandas as pd
from functools import lru_cache
from .data import FEATURES, RANGES, load_data, validate_features
from .train import split

@lru_cache(maxsize=1)
def reference():
    x,_,_,tr,_=split(load_data())
    return x.iloc[tr].copy()

def drift_report(incoming):
    x=validate_features(incoming)
    base=reference()
    rows=[]
    for f in FEATURES:
        if f in RANGES:
            lo,hi=RANGES[f]
            bins=np.arange(lo-.5,hi+1.5)
        else:
            interior=np.unique(np.quantile(base[f],[0,.1,.25,.5,.75,.9,1]))
            bins=np.r_[-np.inf,interior,np.inf]
        a=np.histogram(base[f],bins)[0]
        b=np.histogram(x[f],bins)[0]
        # Additive smoothing for empty bins. No universal PSI alarm threshold.
        p=(a+.5)/(a.sum()+.5*len(a)); q=(b+.5)/(b.sum()+.5*len(b))
        psi=float(np.sum((q-p)*np.log(q/p)))
        rows.append({"feature":f,"psi":psi,"train_median":float(base[f].median()),
          "batch_median":float(x[f].median()),"outside_train_share":float(((x[f]<base[f].min())|(x[f]>base[f].max())).mean())})
    return pd.DataFrame(rows).sort_values("psi",ascending=False,ignore_index=True)
