"""Local inference service. Run: uvicorn src.api:app --host 127.0.0.1 --port 8000."""
from functools import lru_cache
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from .scoring import load_bundle, score, explain_row

app=FastAPI(title="RetainIQ",version="0.2.0",description="Validated historical churn risk scoring. Not calibrated for commercial decisions.")
class Customer(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    call_failure:int=Field(ge=0,le=1_000_000_000)
    complains:int=Field(ge=0,le=1)
    subscription_length:int=Field(ge=1,le=1_000_000_000)
    charge_amount:int=Field(ge=0,le=10)
    seconds_of_use:int=Field(ge=0,le=1_000_000_000)
    frequency_of_use:int=Field(ge=0,le=1_000_000_000)
    frequency_of_sms:int=Field(ge=0,le=1_000_000_000)
    distinct_called_numbers:int=Field(ge=0,le=1_000_000_000)
    tariff_plan:int=Field(ge=1,le=2)
class Batch(BaseModel):
    customers:list[Customer]=Field(min_length=1,max_length=1000)

@lru_cache(maxsize=1)
def bundle(): return load_bundle()

@app.get("/health")
def health():
    return {"status":"ok","model":bundle()["model_name"],"threshold":bundle()["threshold"]}

@app.post("/v1/score")
@app.post("/score",include_in_schema=False)
def predict(customer:Customer):
    df=pd.DataFrame([customer.model_dump()])
    return {"model":bundle()["model_name"],**score(df,bundle()).iloc[0].to_dict(),
            "reference_comparisons":explain_row(df,bundle()).head(3).to_dict(orient="records")}

@app.post("/v1/batch")
@app.post("/batch",include_in_schema=False)
def predict_batch(batch:Batch):
    df=pd.DataFrame([c.model_dump() for c in batch.customers])
    try: return {"predictions":score(df,bundle()).to_dict(orient="records")}
    except ValueError as e: raise HTTPException(status_code=422,detail=str(e)) from e
