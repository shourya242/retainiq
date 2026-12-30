"""RetainIQ — run locally using: streamlit run app.py."""
import json
import os
import altair as alt
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from src.data import ROOT, FEATURES, load_data, validate_features
from src.scoring import load_bundle, score, explain_row, training_reference
from src.ingestion import read_csv_bytes
from src.monitoring import drift_report
from src.insights import ask
from src.workspace import historical_queue, build_queue, queue_view

st.set_page_config(page_title="RetainIQ | Customer Intelligence",page_icon="◈",layout="wide")

@st.cache_resource
def model_bundle(): return load_bundle()
@st.cache_data
def reports():
    return (json.loads((ROOT/"reports/eda.json").read_text()),
            json.loads((ROOT/"artifacts/metrics.json").read_text()),
            pd.read_csv(ROOT/"artifacts/feature_importance.csv"))
@st.cache_data
def data(): return load_data()
def label(s): return s.replace("_"," ").title()
def plot_curves(m):
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    col="#16796b"
    axes[0].plot(m["curves"]["fpr"],m["curves"]["tpr"],color=col,lw=2)
    axes[0].plot([0,1],[0,1],ls="--",color="gray")
    axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="Held-out ROC")
    axes[1].plot(m["curves"]["recall"],m["curves"]["precision"],color=col,lw=2)
    axes[1].axhline(m["holdout_churners"]/m["holdout_rows"],ls="--",color="gray")
    axes[1].set(xlabel="Recall",ylabel="Precision",title="Held-out precision–recall")
    fig.tight_layout()
    return fig

eda,m,importance=reports()
bundle=model_bundle()
df=data()
@st.cache_data
def default_queue():
    return historical_queue()

st.sidebar.title("◈ RetainIQ")
st.sidebar.caption("Customer retention workspace")
nav = ["Overview","Customer scoring","Batch scoring","Insight assistant","Business analysis","Model performance","Explainable AI","Model monitoring","Methodology"]
display = {"Overview":"Overview", "Customer scoring":"Assess a customer", "Batch scoring":"Dataset management",
           "Insight assistant":"Insight assistant","Business analysis":"Customer analytics",
           "Model performance":"ML Lab · Model performance","Explainable AI":"ML Lab · Explainable AI",
           "Model monitoring":"ML Lab · Model monitoring","Methodology":"ML Lab · Methodology"}
if "active_queue" not in st.session_state:
    st.session_state.active_queue=default_queue()
    st.session_state.active_source="Historical UCI holdout"
    st.session_state.reviewed=set()
def go(p): st.session_state.page=p
if st.session_state.pop("open_queue_next",False): st.session_state.page="Overview"
page=st.sidebar.radio("Workspace",nav,format_func=lambda p:display[p],key="page")
st.sidebar.divider()
st.sidebar.markdown("**Active dataset**")
st.sidebar.caption(st.session_state.active_source)
st.sidebar.caption("Shourya Grover · B.Tech CSE (Data Science)")
st.title(display[page].replace("ML Lab · ",""), anchor=False)
if page=="Overview":
    q=st.session_state.active_queue
    reviewed=st.session_state.reviewed
    flagged=int(q.retention_review.sum())
    done=int(q.record.isin(reviewed).sum())
    st.caption(f"Active dataset: {st.session_state.active_source} · review flags require human judgment")
    a,b,c,d=st.columns(4)
    a.metric("Records scored",f"{len(q):,}",border=True)
    b.metric("Pending review",int((q.retention_review & ~q.record.isin(reviewed)).sum()),border=True)
    c.metric("Reviewed",done,border=True)
    d.metric("Flagged for review",flagged,border=True)
    aa,bb=st.columns(2)
    aa.button("Import customer data",on_click=go,args=("Batch scoring",),type="primary",width="stretch")
    bb.button("Assess a customer",on_click=go,args=("Customer scoring",),width="stretch")
    st.subheader("Retention queue")
    f1,f2=st.columns(2)
    status=f1.selectbox("Review status",["Pending review","All records","Reviewed","Lower priority"])
    search=f2.text_input("Search record reference")
    rows=queue_view(q,reviewed,status,search)
    shown=rows[["record","risk_score","complains","subscription_length","review_status","outside_training_range"]].copy()
    st.dataframe(shown,hide_index=True,column_config={"risk_score":st.column_config.NumberColumn("Churn score",format="percent"),"complains":"Complaint","subscription_length":"Tenure (months)","review_status":"Status","record":"Reference","outside_training_range":"Outside training range"})
    if not rows.empty:
        selected=st.selectbox("Select record to inspect",rows.record.tolist())
        r=q.loc[q.record==selected].iloc[0]
        with st.container(border=True):
            st.subheader(selected)
            a,b,c=st.columns(3)
            a.metric("Churn score",f"{r.risk_score:.1%}")
            b.metric("Complaint","Yes" if r.complains else "No")
            c.metric("Tenure",f"{r.subscription_length} months")
            st.caption("Historical source or imported row reference; not a known customer identity.")
            if r.outside_training_range: st.warning("Input outside training range; use extra caution.")
            st.write("Review service experience and contact preferences before any action." if r.retention_review else "Continue ordinary support. A lower score is not a guarantee.")
            with st.expander("Model sensitivity"):
                st.dataframe(explain_row(pd.DataFrame([r[FEATURES]]),bundle).head(5),hide_index=True)
                st.caption("Reference comparisons are not causal effects.")
            if selected in reviewed:
                if st.button("Reopen record"):
                    reviewed.discard(selected); st.rerun()
            elif r.retention_review:
                if st.button("Mark reviewed",type="primary"):
                    reviewed.add(selected); st.rerun()
    else: st.info("No records match this filter.")
    st.download_button("Export filtered queue",rows.to_csv(index=False),"retainiq_review_queue.csv","text/csv")
    st.caption("Review status is stored in this running session only; no customers are contacted. Built-in dataset: fixed historical holdout, not live accounts.")
elif page=="Business analysis":
    st.caption("Historical customer base · months 1–9 observed; churn evaluated at month 12")
    a,b,c,d=st.columns(4)
    a.metric("Customer records",f"{eda['rows']:,}",border=True)
    b.metric("Churned",f"{eda['churn_count']:,}",border=True)
    c.metric("Churn rate",f"{eda['churn_rate']:.1%}",border=True)
    d.metric("Missing cells",eda["missing_cells"],border=True)
    st.subheader("Where was historical churn concentrated?")
    st.caption("Compare customer cohorts by observed churn rate and sample size.")
    l,r=st.columns(2)
    with l:
        complaints=pd.DataFrame(eda["sql"]["complaints"]).assign(segment=["No complaint","Complaint"])
        st.bar_chart(complaints,x="segment",y="churn_pct",color="#177f73",x_label="Complaint history",y_label="Churn (%)")
        st.dataframe(complaints[["segment","customers","churned","churn_pct"]],hide_index=True)
    with r:
        tariff=pd.DataFrame(eda["sql"]["tariff"]).assign(segment=["Pay as you go","Contract"])
        st.bar_chart(tariff,x="segment",y="churn_pct",color="#177f73",x_label="Tariff",y_label="Churn (%)")
        st.dataframe(tariff[["segment","customers","churned","churn_pct"]],hide_index=True)
    st.subheader("Subscription tenure")
    st.dataframe(pd.DataFrame(eda["sql"]["tenure"]),hide_index=True)
    st.info("Complaint and churn are strongly associated in this historical sample. This does not prove that complaints cause churn or that an intervention prevents churn.")
    st.caption(f"{eda['exact_duplicate_candidates']} exact duplicate candidates; identical model input profiles were kept in the same evaluation split.")
elif page=="Model performance":
    h=m["holdout"]
    st.caption(f"Selected model: {label(m['selected_model'])} · {m['holdout_rows']} held-out records · frozen review threshold {h['threshold']:.0%}")
    a,b,c,d=st.columns(4)
    a.metric("Average precision",f"{h['average_precision']:.3f}",border=True)
    b.metric("Recall",f"{h['recall']:.1%}",border=True)
    c.metric("Precision",f"{h['precision']:.1%}",border=True)
    d.metric("ROC-AUC",f"{h['roc_auc']:.3f}",border=True)
    audit=json.loads((ROOT/"artifacts/evaluation.json").read_text())
    with st.expander("95% group-bootstrap uncertainty intervals"):
        interval=pd.DataFrame(audit["intervals"]).T.reset_index(names="metric")
        st.dataframe(interval,hide_index=True)
        st.caption(f"{audit['bootstrap_replicates']} group bootstrap replicates; {audit['holdout_groups']} distinct holdout profiles. Approximate within-sample uncertainty, not a future guarantee.")
    st.subheader("Model comparison — training cross-validation")
    compare=pd.DataFrame(m["cv"]).T.reset_index(names="model")
    st.dataframe(compare[["model","average_precision","roc_auc","f1","recall"]].sort_values("average_precision",ascending=False),hide_index=True)
    fig=plot_curves(m);st.pyplot(fig);plt.close(fig)
    st.subheader("Held-out confusion matrix")
    st.dataframe(pd.DataFrame(h["confusion_matrix"],index=["Actual retained","Actual churned"],columns=["Predicted retained","Flagged for review"]))
    st.caption("Threshold maximizes F2 on training out-of-fold predictions, prioritizing recall. Test results are not used for model selection.")
    st.subheader("Score reliability and review capacity")
    left,right=st.columns(2)
    with left:
        cal=pd.DataFrame(audit["calibration"])
        points=alt.Chart(cal).mark_circle(color="#0F766E",opacity=.85).encode(
            x=alt.X("mean_score:Q",title="Mean estimated score",scale=alt.Scale(domain=[0,1])),
            y=alt.Y("observed_churn:Q",title="Observed churn fraction",scale=alt.Scale(domain=[0,1])),
            size=alt.Size("rows:Q",title="Rows"),tooltip=["bin","rows","mean_score","observed_churn"])
        diagonal=alt.Chart(pd.DataFrame({"x":[0,1],"y":[0,1]})).mark_line(strokeDash=[5,5],color="#8495A0").encode(x="x:Q",y="y:Q")
        st.altair_chart((points+diagonal).properties(title="Holdout reliability"),width="stretch")
        st.caption(f"Brier score: {h['brier_score']:.3f}. Larger points represent more records; not commercially calibrated.")
    with right:
        work=pd.DataFrame(audit["workload"])
        st.line_chart(work,x="threshold",y=["recall","precision","flagged_share"],x_label="Threshold",y_label="Fraction")
        st.caption("Training out-of-fold scores only. The review threshold remains frozen at 0.14.")
    with st.expander("Held-out cohort diagnostics"):
        st.dataframe(pd.DataFrame(audit["cohorts"]),hide_index=True)
        st.caption("Small positive counts make segment recall unstable. These are descriptive checks, not a fairness certification.")
elif page=="Explainable AI":
    st.caption("Model reliance, not causal influence. The bundled model is unchanged.")
    st.subheader("Global model importance")
    st.bar_chart(importance,x="feature",y="mean_ap_decrease",horizontal=True,color="#177f73",y_label="Input feature",x_label="Mean decrease in average precision")
    st.caption("Permutation importance on the held-out data measures model reliance, not causal influence.")
    shap_path=ROOT/"artifacts/shap_importance.csv"
    if shap_path.exists():
        st.subheader("Explainable AI — Tree SHAP")
        shap_data=pd.read_csv(shap_path)
        st.bar_chart(shap_data,x="feature",y="mean_abs_shap",horizontal=True,color="#177f73",x_label="Mean absolute contribution (raw log-odds)",y_label="Model feature")
        st.caption("SHAP values explain model outputs relative to fitted tree paths. They are not evidence of causal influence.")

elif page=="Customer scoring":
    st.caption("Enter historical feature values with the same definitions as the UCI dataset.")
    ref,lo,hi=training_reference()
    with st.form("customer"):
        cs=st.columns(3); inputs={}
        limits={"complains":(0,1),"tariff_plan":(1,2),"charge_amount":(0,10)}
        for i,f in enumerate(FEATURES):
            with cs[i%3]:
                if f in limits:
                    low,high=limits[f]
                    inputs[f]=st.selectbox(label(f),list(range(low,high+1)),index=int(ref[f])-low)
                else:
                    inputs[f]=st.number_input(label(f),min_value=1 if f=="subscription_length" else 0,value=int(ref[f]),step=1)
        submitted=st.form_submit_button("Calculate risk score",type="primary")
    if submitted:
        try:
            x=pd.DataFrame([inputs]);s=score(x,bundle).iloc[0]
            a,b=st.columns(2);a.metric("Estimated churn score",f"{s.risk_score:.1%}")
            b.metric("Review flag","Review" if s.retention_review else "Lower priority")
            if s.outside_training_range: st.warning("At least one input falls outside the model's training range. Treat this output with additional caution.")
            st.subheader("Model sensitivity to reference values")
            e=explain_row(x,bundle).head(5)
            st.dataframe(e,hide_index=True)
            st.caption("Score delta = original estimate minus estimate with one feature replaced by its training median. These changes are not additive or causal; correlated inputs may produce unrealistic combinations.")
            if s.retention_review:
                st.info("Suggested next step: a human retention agent can review the customer's service experience and contact preferences. Do not automate offers solely from the model score.")
            else: st.info("Suggested next step: continue ordinary service support. A lower model score is not a guarantee of retention.")
        except ValueError as exc: st.error(str(exc))
elif page=="Batch scoring":
    st.caption("Import a dataset matching the nine service features. The frozen model scores new records; labels and additional columns are ignored.")
    st.markdown("**Active dataset:** "+st.session_state.active_source)
    if st.button("Restore historical holdout"):
        st.session_state.active_queue=default_queue()
        st.session_state.active_source="Historical UCI holdout"
        st.session_state.reviewed=set()
        st.rerun()
    st.download_button("Download example input schema",validate_features(df).head(5).to_csv(index=False),"retainiq_example.csv","text/csv")
    upload=st.file_uploader("Upload customer feature CSV (10 MB max)",type=["csv"])
    if upload:
        try:
            x=read_csv_bytes(upload.getvalue());predictions=score(x,bundle)
            out=pd.concat([x.reset_index(drop=True),predictions.reset_index(drop=True)],axis=1)
            a,b,c=st.columns(3)
            a.metric("Rows scored",len(out));b.metric("Flagged for review",int(out.retention_review.sum()));c.metric("Outside training range",int(out.outside_training_range.sum()))
            out.insert(0,"record_number",range(1,len(out)+1))
            st.dataframe(out.head(100),hide_index=True)
            if st.button("Open imported dataset in review queue",type="primary"):
                st.session_state.active_queue=build_queue(x,bundle)
                st.session_state.active_source=f"Imported CSV · {len(x):,} rows"
                st.session_state.reviewed=set()
                st.session_state.open_queue_next=True
                st.rerun()
            st.caption("Inspect incoming distributions in ML Lab → Model monitoring after importing.")
            st.download_button("Download all scored rows",out.to_csv(index=False),"retainiq_scores.csv","text/csv")
        except (ValueError,pd.errors.ParserError) as exc:st.error(f"Cannot process this file: {exc}")
    st.caption("CSV contents are processed by this running Python server. Keep the app local for private data; never upload confidential customer data to an untrusted hosted instance.")
elif page=="Model monitoring":
    st.caption("Compare the active dataset with training. Changes in input distributions do not establish model performance degradation.")
    current=st.session_state.active_queue
    drift=drift_report(current[FEATURES])
    st.markdown("**Active dataset:** "+st.session_state.active_source)
    st.bar_chart(drift,x="feature",y="psi",horizontal=True,color="#0F766E",x_label="Population stability index")
    st.dataframe(drift,hide_index=True)
    if len(current)<100: st.warning("Fewer than 100 incoming records: distribution comparisons may be very noisy.")
    st.caption("Higher PSI suggests distribution differences from training; no outcome labels are used.")
elif page=="Insight assistant":
    st.caption("Ask about the study. Results are rendered from versioned evidence, not invented by a language model.")
    if "insight_prompt" not in st.session_state: st.session_state.insight_prompt=""
    examples=["What drives historical churn?","How well does the model perform?","How many customers are flagged for review?"]
    for col,q in zip(st.columns(3),examples):
        if col.button(q,width="stretch"): st.session_state.insight_prompt=q
    question=st.text_area("Question",key="insight_prompt",max_chars=500,placeholder="Ask about churn, complaints, tariff, thresholds or model performance.")
    llm=st.checkbox("Use optional local LLM for evidence selection",disabled=not bool(os.environ.get("OLLAMA_MODEL")))
    st.caption("No cloud API or raw customer data is sent. Local LLM mode requires an explicitly configured Ollama model; the default is deterministic retrieval.")
    if st.button("Find evidence",type="primary"):
        try:
            with st.spinner("Retrieving evidence…"):
                result=ask(question,llm)
            st.caption(result["mode"])
            if not result["facts"]: st.info("No relevant evidence in this study. Try a question about the dataset or model.")
            for fact in result["facts"]:
                with st.container(border=True):
                    st.markdown("**"+fact["title"]+"**")
                    st.write(fact["text"])
                    st.caption("Source: "+fact["source"])
        except ValueError as exc: st.error(str(exc))
else:
    st.markdown("""
**Data:** Iranian Churn (UCI, 2020; CC BY 4.0). Nine months of service data precede the three-month planning gap. The source contains an ordinal charge field, not actual currency revenue.

**Preparation:** nine non-demographic service features, plus three call/SMS ratios. Age, age group, status and opaque customer-value score are excluded. Exact duplicate candidates are retained; identical model inputs are grouped before splits.

**Evaluation:** nested stages are distinct: fixed group-aware holdout, five-fold group-aware training comparisons, and frozen F2 threshold. Average precision selects the model.

**Limitations:** a single historical telecom dataset cannot establish transferability, temporal stability, fairness, calibrated commercial probabilities or the effect of a retention intervention. Retention flags are for human evaluation, not automatic action.
""")
