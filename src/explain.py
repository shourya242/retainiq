"""Tree SHAP explanations in raw log-odds units for the selected tree model."""
import numpy as np
import pandas as pd
import shap
from .scoring import load_bundle
from .data import ROOT, FEATURES, ENGINEERED, load_data
from .train import split
def main():
    bundle=load_bundle(); model=bundle["model"]
    estimator=model.named_steps["classifier"]
    if bundle["model_name"] not in {"hist_gradient_boosting","random_forest","decision_tree"}:
        raise ValueError("This Tree SHAP report requires a tree-based selected model.")
    x,y,g,tr,te=split(load_data())
    # Deterministic subset of held-out rows, path-dependent background from the fitted training trees.
    inputs=model[:-1].transform(x.iloc[te])
    explanation=shap.TreeExplainer(estimator,feature_perturbation="tree_path_dependent")(inputs)
    values=np.asarray(explanation.values)
    if values.ndim==3: values=values[:,:,1]
    if bundle["model_name"]=="hist_gradient_boosting":
        actual=estimator.decision_function(inputs)
        base=np.asarray(explanation.base_values).reshape(-1)
        max_error=float(np.max(np.abs(base+values.sum(axis=1)-actual)))
        assert max_error<1e-4, max_error
    report=pd.DataFrame({"feature":FEATURES+ENGINEERED,"mean_abs_shap":np.abs(values).mean(axis=0)}).sort_values("mean_abs_shap",ascending=False)
    report.to_csv(ROOT/"artifacts/shap_importance.csv",index=False)
    print(report.to_string(index=False))
    return report
if __name__=="__main__":main()
