"""Load the locally generated model and serve validated scores."""
import json
import joblib
import numpy as np
import pandas as pd
from .data import ROOT, FEATURES, validate_features, load_data
from .train import split

ART=ROOT/"artifacts"

def load_bundle():
    # Never load uploaded or third-party pickle/joblib files.
    return joblib.load(ART/"model.joblib")

def training_reference():
    df=load_data(); x,_,_,tr,_=split(df)
    ref=x.iloc[tr]
    return ref.median(),ref.min(),ref.max()

def score(df,bundle=None):
    bundle=load_bundle() if bundle is None else bundle
    x=validate_features(df)
    if len(x)>50_000:
        raise ValueError("Score no more than 50,000 rows at once.")
    p=bundle["model"].predict_proba(x)[:,1]
    _,low,high=training_reference()
    outside=((x<low)|(x>high)).any(axis=1).to_numpy()
    return pd.DataFrame({"risk_score":p,"retention_review":p>=bundle["threshold"],
                         "outside_training_range":outside},index=x.index)

def explain_row(df,bundle=None):
    """One-variable reference comparisons, not causal or additive effects."""
    bundle=load_bundle() if bundle is None else bundle
    x=validate_features(df)
    if len(x)!=1: raise ValueError("Use one record for local explanations.")
    ref,_,_=training_reference()
    baseline=float(bundle["model"].predict_proba(x)[0,1])
    rows=pd.concat([x]*len(FEATURES),ignore_index=True)
    for i,c in enumerate(FEATURES):
        rows.loc[i,c]=int(ref[c])
    changed=bundle["model"].predict_proba(rows)[:,1]
    return pd.DataFrame({"feature":FEATURES,"observed":x.iloc[0].to_numpy(),
                         "reference":ref[FEATURES].to_numpy(),"score_delta":baseline-changed}).sort_values(
                             "score_delta",key=lambda s:s.abs(),ascending=False)
