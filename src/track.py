"""Log measured experiment results to a local MLflow tracking store."""
import argparse,json
from pathlib import Path
import mlflow
from .data import ROOT
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tracking-uri",default=(ROOT/"mlruns").as_uri())
    args=p.parse_args()
    metrics=json.loads((ROOT/"artifacts/metrics.json").read_text())
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("RetainIQ churn experiments")
    run_ids={}
    for name,result in metrics["cv"].items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({"model":name,"seed":metrics["random_seed"],"split":"5-fold stratified group CV","selection_metric":"average_precision","training_rows":metrics["train_rows"]})
            mlflow.log_metrics({f"oof_{k}":v for k,v in result.items() if isinstance(v,(float,int))})
            if name==metrics["selected_model"]:
                mlflow.log_metrics({f"holdout_{k}":v for k,v in metrics["holdout"].items() if isinstance(v,(float,int))})
                mlflow.log_artifact(str(ROOT/"artifacts/metrics.json"))
                mlflow.log_artifact(str(ROOT/"artifacts/model.joblib"))
                mlflow.set_tag("selected","true")
            run_ids[name]=run.info.run_id
    (ROOT/"reports/mlflow_runs.json").write_text(json.dumps({"experiment":"RetainIQ churn experiments","run_ids":run_ids,"note":"Local execution; recreate tracking store by running python -m src.track."},indent=2))
    print(run_ids)
if __name__=="__main__":main()
