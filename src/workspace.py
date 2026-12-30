"""Review workflow helpers. IDs identify rows only, not people."""
import pandas as pd
from .data import ROOT, FEATURES, validate_features, load_data
from .scoring import score

def build_queue(features, bundle=None, *, ids=None):
    """Return a queue from valid inputs and the frozen model."""
    x = validate_features(features).reset_index(drop=True)
    if ids is None:
        ids = [f"IMP-{i+1:05d}" for i in range(len(x))]
    if len(ids)!=len(x) or len(set(ids))!=len(x):
        raise ValueError("Record references must be unique and match row count.")
    out = pd.concat([x, score(x,bundle).reset_index(drop=True)],axis=1)
    out.insert(0,"record",list(ids))
    return out.sort_values(["risk_score","record"],ascending=[False,True],ignore_index=True)

def historical_queue(bundle=None):
    """Use only the fixed holdout, so the example does not score training rows."""
    idx=pd.read_csv(ROOT/"artifacts/holdout_predictions.csv")["row_index"].tolist()
    return build_queue(load_data().iloc[idx],bundle,ids=[f"UCI-{i+1:04d}" for i in idx])

def queue_view(queue, reviewed, selection="Pending review", search=""):
    result=queue.copy()
    result["review_status"]="Lower priority"
    result.loc[result.retention_review,"review_status"]="Pending review"
    result.loc[result.record.isin(reviewed),"review_status"]="Reviewed"
    if selection!="All records":
        result=result[result.review_status==selection]
    if search.strip():
        result=result[result.record.str.contains(search.strip(),case=False,regex=False)]
    return result.reset_index(drop=True)
