import json
import os
import unittest
from unittest.mock import patch
import httpx
import numpy as np
import pandas as pd
from src.data import ROOT, FEATURES, load_data, validate_features
from src.ingestion import read_csv_bytes
from src.monitoring import reference,drift_report
from src.insights import ask
from src.scoring import score
from src.train import split,choose_threshold
from fastapi.testclient import TestClient
from src.api import app

class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.data=load_data()
        self.example=validate_features(self.data.head(2))
    def test_valid_csv(self):
        data=read_csv_bytes(self.example.to_csv(index=False).encode())
        pd.testing.assert_frame_equal(data,self.example)
    def test_duplicate_and_malformed_csv(self):
        for raw in [b'complains,complains\n1,0',b'a,b\n1,2,3',b'\xff']:
            with self.assertRaises(ValueError): read_csv_bytes(raw)
    def test_bad_value(self):
        for value in ["1.5","inf","1000000001","-1",True]:
            x=self.example.copy().astype(object);x.loc[0,"call_failure"]=value
            with self.assertRaises(ValueError): validate_features(x)
    def test_drift(self):
        df=reference().reset_index(drop=True)
        self.assertTrue(np.allclose(drift_report(df).psi,0))
        shifted=df.copy();shifted["call_failure"]+=100
        self.assertGreater(drift_report(shifted).set_index("feature").loc["call_failure","psi"],0)
    def test_metrics_reproducible(self):
        m=json.loads((ROOT/"artifacts/metrics.json").read_text())
        h=pd.read_csv(ROOT/"artifacts/holdout_predictions.csv")
        o=pd.read_csv(ROOT/"artifacts/train_oof_predictions.csv")
        _,_,_,tr,te=split(self.data)
        self.assertEqual(set(h.row_index),set(te));self.assertEqual(set(o.row_index),set(tr))
        self.assertAlmostEqual(choose_threshold(o.label,o.risk_score),m["holdout"]["threshold"])
        p=score(self.data.iloc[h.row_index]).risk_score
        self.assertTrue(np.allclose(p,h.risk_score))
    def test_insights(self):
        self.assertTrue(ask("what is the model recall?")["facts"])
        self.assertFalse(ask("unrelated dinosaur astronomy")["facts"])
    def test_llm_routing(self):
        with patch.dict(os.environ,{"OLLAMA_MODEL":"local-model"}):
            transport=httpx.MockTransport(lambda req: httpx.Response(200,json={"message":{"content":json.dumps({"ids":["evaluation"]})}}))
            with httpx.Client(transport=transport) as client:
                r=ask("How is the model doing?",True,client)
                self.assertEqual(r["mode"],"Local LLM evidence routing")
                self.assertEqual(r["facts"][0]["id"],"evaluation")
            transport=httpx.MockTransport(lambda req: httpx.Response(200,json={"message":{"content":json.dumps({"ids":["invented"]})}}))
            with httpx.Client(transport=transport) as client:
                self.assertIn("unavailable",ask("recall",True,client)["mode"])
    def test_versioned_api(self):
        c=TestClient(app)
        payload={k:int(self.example.iloc[0][k]) for k in FEATURES}
        self.assertEqual(c.post("/v1/score",json=payload).status_code,200)
        payload["call_failure"]=1000000001
        self.assertEqual(c.post("/v1/score",json=payload).status_code,422)
