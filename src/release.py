"""Record/check data and model artifact integrity; not an authenticity signature."""
import argparse
import hashlib
import json
from .data import ROOT
FILES=["data/Customer Churn.csv","artifacts/model.joblib","artifacts/metrics.json",
       "artifacts/feature_importance.csv","artifacts/shap_importance.csv","artifacts/holdout_predictions.csv",
       "artifacts/train_oof_predictions.csv","artifacts/evaluation.json","reports/eda.json"]
def manifest():
    return {"version":"0.2.0","sha256":{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in FILES}}
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--check",action="store_true")
    args=parser.parse_args();path=ROOT/"artifacts/release_manifest.json"
    if args.check:
        if json.loads(path.read_text())!=manifest(): raise SystemExit("Release artifact checksum mismatch; regenerate manifests after trusted rebuild.")
        print("Release artifacts verified.")
    else:
        path.write_text(json.dumps(manifest(),indent=2)+"\n");print("Release manifest generated.")
if __name__=="__main__":main()
