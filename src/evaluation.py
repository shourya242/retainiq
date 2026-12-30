"""Post-selection audits. Never feed held-out diagnostics back into model selection."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, recall_score, precision_score
from .data import ROOT, load_data, group_fingerprints
from .train import split

ART = ROOT / "artifacts"

def audit():
    m = json.loads((ART/"metrics.json").read_text())
    h = pd.read_csv(ART/"holdout_predictions.csv")
    o = pd.read_csv(ART/"train_oof_predictions.csv")
    df = load_data()
    _,y,groups,tr,te = split(df)
    assert set(h.row_index)==set(te) and set(o.row_index)==set(tr)
    assert np.array_equal(h.label,y[h.row_index]) and np.array_equal(o.label,y[o.row_index])
    Y=h.label.to_numpy(); P=h.risk_score.to_numpy(); threshold=m["holdout"]["threshold"]
    ids=groups[h.row_index]
    group_rows=[np.flatnonzero(ids==g) for g in np.unique(ids)]
    rng=np.random.default_rng(2027)
    results=[]
    for _ in range(500):
        ix=np.concatenate([group_rows[i] for i in rng.integers(0,len(group_rows),len(group_rows))])
        yy,pp=Y[ix],P[ix]
        if len(np.unique(yy))<2: continue
        results.append([average_precision_score(yy,pp),roc_auc_score(yy,pp),
                        recall_score(yy,pp>=threshold,zero_division=0),
                        precision_score(yy,pp>=threshold,zero_division=0)])
    intervals={k:{"low":float(l),"high":float(u)} for k,(l,u) in zip(
        ["average_precision","roc_auc","recall","precision"],np.quantile(results,[.025,.975],axis=0).T)}
    calibration=[]
    for i in range(10):
        lo,hi=i/10,(i+1)/10
        mask=(P>=lo)&((P<hi) if i<9 else (P<=hi))
        if mask.any():
            calibration.append({"bin":f"{lo:.1f}–{hi:.1f}","mean_score":float(P[mask].mean()),
               "observed_churn":float(Y[mask].mean()),"rows":int(mask.sum())})
    workload=[]
    for t in sorted(set(np.round(np.linspace(.05,.95,19),2))|{threshold}):
        flags=o.risk_score>=t
        workload.append({"threshold":float(t),"flagged_share":float(flags.mean()),
          "precision":float(precision_score(o.label,flags,zero_division=0)),
          "recall":float(recall_score(o.label,flags,zero_division=0))})
    cohorts=[]
    for f in ["tariff_plan","complains"]:
        v=df.iloc[h.row_index][f].to_numpy()
        for level in np.unique(v):
            mask=v==level
            cohorts.append({"feature":f,"value":int(level),"rows":int(mask.sum()),
                "positives":int(Y[mask].sum()),"flagged":int((P[mask]>=threshold).sum()),
                "recall":float(recall_score(Y[mask],P[mask]>=threshold,zero_division=0)) if Y[mask].sum() else None,
                "precision":float(precision_score(Y[mask],P[mask]>=threshold,zero_division=0)) if (P[mask]>=threshold).sum() else None})
    result={"bootstrap_replicates":len(results),"holdout_groups":len(group_rows),
            "intervals":intervals,"calibration":calibration,"workload":workload,"cohorts":cohorts}
    (ART/"evaluation.json").write_text(json.dumps(result,indent=2))
    return result

if __name__=="__main__":
    print(json.dumps(audit()["intervals"],indent=2))
