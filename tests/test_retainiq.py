import unittest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from src.data import load_data, validate_features, engineer, FEATURES
from src.train import split
from src.scoring import score, explain_row
from src.api import app

class RetainIQTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=load_data()
        cls.example=validate_features(cls.data.head(1))
    def test_data(self):
        self.assertEqual(self.data.shape,(3150,14))
        self.assertEqual(int(self.data.churn.sum()),495)
    def test_no_group_leakage(self):
        _,_,g,tr,te=split(self.data)
        self.assertFalse(set(g[tr]) & set(g[te]))
    def test_validation(self):
        with self.assertRaises(ValueError): validate_features(self.example.drop(columns=FEATURES[0]))
        x=self.example.copy();x["complains"]=3
        with self.assertRaises(ValueError): validate_features(x)
    def test_zero_division(self):
        x=self.example.copy();x["frequency_of_use"]=0
        self.assertTrue(np.isfinite(engineer(x).to_numpy()).all())
    def test_scoring(self):
        result=score(self.example)
        self.assertTrue(result.risk_score.between(0,1).all())
        self.assertEqual(len(explain_row(self.example)),len(FEATURES))
    def test_api(self):
        c=TestClient(app)
        self.assertEqual(c.get("/health").status_code,200)
        payload={f:int(self.example.iloc[0][f]) for f in FEATURES}
        r=c.post("/score",json=payload)
        self.assertEqual(r.status_code,200,r.text)
        self.assertTrue(0<=r.json()["risk_score"]<=1)
        self.assertEqual(c.post("/batch",json={"customers":[payload,payload]}).status_code,200)
        payload["complains"]=9
        self.assertEqual(c.post("/score",json=payload).status_code,422)
    def test_streamlit_pages(self):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_file(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "app.py"),default_timeout=30).run()
        self.assertEqual(len(at.exception),0)
        pending=int(at.metric[1].value)
        next(b for b in at.button if b.label=="Mark reviewed").click().run()
        self.assertEqual(int(at.metric[1].value),pending-1)
        self.assertEqual(int(at.metric[2].value),1)
        for p in ["Business analysis","Model performance","Explainable AI","Model monitoring","Customer scoring","Batch scoring","Insight assistant","Methodology"]:
            at.sidebar.radio[0].set_value(p).run()
            self.assertEqual(len(at.exception),0, str(at.exception))
        at.sidebar.radio[0].set_value("Customer scoring").run()
        at.button[0].click().run()
        self.assertEqual(len(at.exception),0)
if __name__=="__main__":unittest.main()
