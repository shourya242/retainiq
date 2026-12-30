"""Reproducible training, CV model comparison, and held-out evaluation."""
import json
import platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, accuracy_score,
    precision_score, recall_score, f1_score, fbeta_score, confusion_matrix,
    brier_score_loss, roc_curve, precision_recall_curve)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from .data import ROOT, FEATURES, TARGET, load_data, validate_features, group_fingerprints, engineer

SEED = 42
ART = ROOT / "artifacts"

def pipeline(estimator):
    return Pipeline([("features", FunctionTransformer(engineer, validate=False)),
                     ("scale", StandardScaler()), ("classifier", estimator)])

def candidates():
    return {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        "decision_tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=12, class_weight="balanced", random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=220, min_samples_leaf=4, class_weight="balanced_subsample", random_state=SEED, n_jobs=2),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.0, random_state=SEED),
    }

def metrics(y, p, threshold):
    pred = p >= threshold
    return {"threshold":float(threshold), "accuracy":accuracy_score(y,pred),
            "precision":precision_score(y,pred,zero_division=0), "recall":recall_score(y,pred,zero_division=0),
            "f1":f1_score(y,pred,zero_division=0), "f2":fbeta_score(y,pred,beta=2,zero_division=0),
            "roc_auc":roc_auc_score(y,p), "average_precision":average_precision_score(y,p),
            "brier_score":brier_score_loss(y,p), "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()}

def choose_threshold(y, p):
    grid=np.linspace(.05,.95,91)
    return float(max(grid, key=lambda t: (fbeta_score(y,p>=t,beta=2,zero_division=0), t)))

def split(df):
    x = validate_features(df)
    y = df[TARGET].to_numpy()
    groups = group_fingerprints(df)
    train, test = next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(x,y,groups))
    assert not set(groups[train]) & set(groups[test])
    return x,y,groups,train,test

def main():
    ART.mkdir(exist_ok=True)
    df=load_data(); x,y,g,tr,te=split(df)
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED+1)
    folds=list(cv.split(x.iloc[tr],y[tr],g[tr]))
    comparisons={}; oo={}; models={}
    for name, est in candidates().items():
        pipe=pipeline(est)
        p=cross_val_predict(pipe,x.iloc[tr],y[tr],cv=folds,method="predict_proba",n_jobs=1)[:,1]
        threshold=choose_threshold(y[tr],p)
        comparisons[name]=metrics(y[tr],p,threshold)
        oo[name]=p
        models[name]=pipe
        print(name, "OOF AP", round(comparisons[name]["average_precision"],4), flush=True)
    winner=max(comparisons,key=lambda n:comparisons[n]["average_precision"])
    fitted=clone(models[winner]).fit(x.iloc[tr],y[tr])
    p=fitted.predict_proba(x.iloc[te])[:,1]; threshold=comparisons[winner]["threshold"]
    holdout=metrics(y[te],p,threshold)
    # Test results are reported ONLY for the selected model. Never use test to select.
    perm=permutation_importance(fitted,x.iloc[te],y[te],scoring="average_precision",n_repeats=10,random_state=SEED,n_jobs=1)
    importance=pd.DataFrame({"feature":FEATURES,"mean_ap_decrease":perm.importances_mean,"std":perm.importances_std}).sort_values("mean_ap_decrease",ascending=False)
    importance.to_csv(ART/"feature_importance.csv",index=False)
    pd.DataFrame({"row_index":te,"label":y[te],"risk_score":p,"predicted_churn":(p>=threshold).astype(int)}).to_csv(ART/"holdout_predictions.csv",index=False)
    pd.DataFrame({"row_index":tr,"label":y[tr],"risk_score":oo[winner]}).to_csv(ART/"train_oof_predictions.csv",index=False)
    fpr,tpr,_=roc_curve(y[te],p); prec,rec,_=precision_recall_curve(y[te],p)
    results={"dataset_rows":len(df),"churners":int(y.sum()),"train_rows":len(tr),"holdout_rows":len(te),
             "train_churners":int(y[tr].sum()),"holdout_churners":int(y[te].sum()),
             "unique_input_groups":int(len(set(g))),"group_overlap":0,"random_seed":SEED,
             "selection_metric":"average_precision (training out-of-fold)",
             "threshold_policy":"maximize F2 on training out-of-fold scores, then freeze",
             "selected_model":winner,"cv":comparisons,"holdout":holdout,
             "curves":{"fpr":fpr.tolist(),"tpr":tpr.tolist(),"precision":prec.tolist(),"recall":rec.tolist()},
             "versions":{"python":platform.python_version(),"sklearn":sklearn.__version__,"pandas":pd.__version__,"numpy":np.__version__}}
    (ART/"metrics.json").write_text(json.dumps(results,indent=2))
    joblib.dump({"model":fitted,"threshold":threshold,"features":FEATURES,"model_name":winner,"versions":results["versions"]},ART/"model.joblib",compress=3)
    print(json.dumps({"selected_model":winner,"holdout":holdout,"train_rows":len(tr),"holdout_rows":len(te)},indent=2))
    return results

if __name__=="__main__": main()
