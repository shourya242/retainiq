"""Reproducible descriptive analytics, SQL and association test."""
import json
import sqlite3
import pandas as pd
from scipy.stats import chi2_contingency
from .data import ROOT, TARGET, load_data, group_fingerprints
REPORTS=ROOT/"reports"
def main():
    REPORTS.mkdir(exist_ok=True)
    df=load_data()
    con=sqlite3.connect(REPORTS/"churn.sqlite")
    df.to_sql("customers",con,if_exists="replace",index=False)
    sql={
      "complaints": "SELECT complains, COUNT(*) AS customers, SUM(churn) AS churned, ROUND(100.0*AVG(churn),2) AS churn_pct FROM customers GROUP BY complains",
      "tariff": "SELECT tariff_plan, COUNT(*) AS customers, SUM(churn) AS churned, ROUND(100.0*AVG(churn),2) AS churn_pct FROM customers GROUP BY tariff_plan",
      "tenure": """WITH segmented AS (SELECT *, CASE WHEN subscription_length < 12 THEN 'Under 12' WHEN subscription_length < 24 THEN '12–23' WHEN subscription_length < 36 THEN '24–35' ELSE '36+' END AS tenure_band FROM customers) SELECT tenure_band, COUNT(*) AS customers, SUM(churn) AS churned, ROUND(100.0*AVG(churn),2) AS churn_pct FROM segmented GROUP BY tenure_band ORDER BY MIN(subscription_length)""",
      "usage": "SELECT churn, COUNT(*) AS customers, ROUND(AVG(seconds_of_use),2) AS avg_call_seconds, ROUND(AVG(frequency_of_sms),2) AS avg_sms, ROUND(AVG(customer_value),2) AS avg_value_score FROM customers GROUP BY churn",
    }
    data={}
    for name,query in sql.items():
        data[name]=pd.read_sql_query(query,con).to_dict(orient="records")
    con.close()
    (REPORTS/"queries.sql").write_text("\n\n".join("-- "+n+"\n"+q+";" for n,q in sql.items())+"\n")
    table=pd.crosstab(df.complains,df.churn)
    chi2,p,dof,expected=chi2_contingency(table,correction=False)
    report={"rows":len(df),"columns":len(df.columns),"missing_cells":int(df.isna().sum().sum()),
            "exact_duplicate_candidates":int(df.duplicated().sum()),"unique_model_input_profiles":int(len(set(group_fingerprints(df)))),
            "churn_count":int(df.churn.sum()),"churn_rate":float(df.churn.mean()),
            "complaint_churn_association":{"chi_square":float(chi2),"p_value":float(p),"degrees_of_freedom":int(dof),
             "caution":"Exploratory association only. Independence is not verified, duplicate profiles exist, and this is not causal evidence."},
            "sql":data}
    (REPORTS/"eda.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report
if __name__=="__main__": main()
