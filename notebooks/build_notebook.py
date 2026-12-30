"""Build and execute the walkthrough notebook; run from project root."""
import nbformat as nbf
import contextlib, io, base64, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
root=Path(__file__).resolve().parents[1]
nb=nbf.v4.new_notebook()
md=nbf.v4.new_markdown_cell
code=nbf.v4.new_code_cell
nb.cells=[
md("""# RetainIQ | Customer churn intelligence
Shourya Grover · applied data science portfolio project (AI-assisted)

**Question:** Can nine months of historical telecom service features identify churn by month twelve? This notebook uses the real UCI Iranian Churn dataset (CC BY 4.0; DOI 10.24432/C5JW3Z). Monthly charge is ordinal, not currency. Results are historical, not causal or proof of future performance."""),
code("""from pathlib import Path
import sys
root = Path.cwd()
if not (root / 'src').exists(): root = root.parent
sys.path.insert(0, str(root))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.data import load_data, FEATURES, TARGET, engineer
from src.analytics import main as analyze
from src.train import split, main as train
from src.scoring import load_bundle, score, explain_row
df = load_data()
df.head()"""),
md("## 1. Data quality and class imbalance\nInspect missingness and duplicates. Don't automatically drop indistinguishable profiles when there is no unique customer ID."),
code("""quality = pd.DataFrame({'dtype': df.dtypes.astype(str), 'missing': df.isna().sum(), 'unique': df.nunique()})
display(quality)
print('Exact duplicate candidates:', df.duplicated().sum())
print('Churn rate:', round(df.churn.mean(),4))
df.churn.value_counts().sort_index().plot.bar(color=['#3e6960','#cc8262'], title='Historical class balance', rot=0)
plt.xticks([0,1],['Retained','Churned']); plt.ylabel('Records'); plt.show()"""),
md("## 2. SQL and exploratory statistics\nThe SQL results describe associations, not causation. The chi-square test is illustrative: duplicate profiles and unknown independence limit its interpretation."),
code("""eda = analyze()
comparison = pd.DataFrame(eda['sql']['complaints'])
display(comparison)
print('Chi-square statistic:', round(eda['complaint_churn_association']['chi_square'],2))
comparison.plot.bar(x='complains', y='churn_pct', rot=0, color='#178071', legend=False, title='Complaint history and historical churn')
plt.ylabel('Churn (%)'); plt.xticks([0,1],['No complaint','Complaint']); plt.show()"""),
code("""data2 = pd.DataFrame(eda['sql']['tariff'])
display(data2)
df.groupby('churn')[['seconds_of_use','frequency_of_sms']].mean().round(2)"""),
md("## 3. Model input and leakage control\nAvoid age and current activity status, opaque customer-value scores, and any target fields. Group identical input fingerprints before splitting. Use train-only preprocessing and model selection."),
code("""x,y,g,tr,te=split(df)
print('Train:',len(tr),'Holdout:',len(te),'Overlapping groups:',len(set(g[tr]) & set(g[te])))
engineer(x.head())"""),
md("## 4. Train and select models\nCompare all candidates on grouped five-fold training out-of-fold predictions, select using average precision, and freeze the threshold using F2 (recall emphasis). Only then evaluate the selected model on the held-out data."),
code("""results=train()
cv=pd.DataFrame(results['cv']).T
display(cv[['average_precision','roc_auc','precision','recall','f1']].sort_values('average_precision',ascending=False))
cv.average_precision.sort_values().plot.barh(color='#178071',title='Training out-of-fold average precision')
plt.xlim(0,1);plt.show()"""),
md("## 5. Held-out results\nCompare discrimination and classification metrics. Accuracy alone is misleading when the positive class is uncommon."),
code("""h=results['holdout']
display(pd.DataFrame([h]).drop(columns='confusion_matrix'))
display(pd.DataFrame(h['confusion_matrix'],index=['Actual retained','Actual churn'],columns=['Predicted retained','Flagged']))
fig,ax=plt.subplots(1,2,figsize=(10,4))
c=results['curves']
ax[0].plot(c['fpr'],c['tpr'],color='#178071');ax[0].plot([0,1],[0,1],'--',color='gray');ax[0].set(xlabel='FPR',ylabel='TPR',title='ROC curve')
ax[1].plot(c['recall'],c['precision'],color='#178071');ax[1].axhline(results['holdout_churners']/results['holdout_rows'],linestyle='--',color='gray');ax[1].set(xlabel='Recall',ylabel='Precision',title='Precision–recall curve')
plt.tight_layout();plt.show()"""),
md("## 6. Explainable AI\nPermutation importance measures a decrease in average precision after shuffling each raw feature. Tree SHAP attributes model log-odds across model features; correlated features and engineered ratios complicate causal interpretation."),
code("""from src.explain import main as explain
shap_report=explain()
display(shap_report)
shap_report.set_index('feature').mean_abs_shap.sort_values().plot.barh(color='#178071',figsize=(8,5))
plt.xlabel('Mean absolute SHAP contribution');plt.show()"""),
md("## 7. Inference\nLoad the locally generated model and predict on a source record without reading its target. Feature sensitivity compares one variable to its training median; it is not a causal recommendation."),
code("""bundle=load_bundle()
example=x.iloc[[te[0]]]
display(example)
display(score(example,bundle))
display(explain_row(example,bundle).head())"""),
md('## 8. Release candidate: model diagnostics and monitoring\nThe classifier and threshold are unchanged. Confidence intervals use group-bootstrap resampling of the fixed historical holdout. Threshold/workload trade-offs use training-only OOF scores. PSI compares incoming unlabeled features against the training distribution; it does not measure performance.'),
code('from src.evaluation import audit\naudit_result = audit()\ndisplay(pd.DataFrame(audit_result["intervals"]).T)\ndisplay(pd.DataFrame(audit_result["calibration"]))'),
code('from src.monitoring import drift_report\nfrom src.data import validate_features\n# Use source records as an example incoming batch, not a new external validation dataset.\nincoming = validate_features(df.head(100))\ndisplay(drift_report(incoming))'),
code('from src.insights import ask\nask("What is the held-out recall and precision?")'),
md('## 9. Deployment and limitations\nSee the README, model card and architecture. Default assistant is evidence retrieval; optional Ollama routing is tested using a mocked HTTP transport, not a live LLM. RetainIQ is a historical research prototype, not a validated commercial decision system. The user should review and reproduce the code before showcasing it.')
]
nb.metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}
out=root/"notebooks"/"RetainIQ_Walkthrough.ipynb"
nbf.write(nb,out)
# In-process execution avoids starting a local network-bound Jupyter kernel.
# Every code cell is actually executed; display, stdout and figures are retained.
os.chdir(root)
namespace={"__name__":"__main__"}
def capture_display(obj):
    data={"text/plain":repr(obj)}
    if hasattr(obj,"_repr_html_"):
        data["text/html"]=obj._repr_html_()
    outputs.append(nbf.v4.new_output("display_data",data=data,metadata={}))
def capture_show(*args,**kwargs):
    for num in plt.get_fignums():
        fig=plt.figure(num);buf=io.BytesIO();fig.savefig(buf,format="png",dpi=125,bbox_inches="tight")
        outputs.append(nbf.v4.new_output("display_data",data={"image/png":base64.b64encode(buf.getvalue()).decode()},metadata={}))
        plt.close(fig)
namespace["display"]=capture_display
plt.show=capture_show
import ast
count=0
for cell in nb.cells:
    if cell.cell_type!="code":continue
    count+=1;outputs=[];capture=io.StringIO()
    tree=ast.parse(cell.source)
    with contextlib.redirect_stdout(capture):
        if tree.body and isinstance(tree.body[-1],ast.Expr):
            last=tree.body.pop()
            exec(compile(tree,"<notebook>","exec"),namespace)
            val=eval(compile(ast.Expression(last.value),"<notebook>","eval"),namespace)
            if val is not None:capture_display(val)
        else:exec(compile(tree,"<notebook>","exec"),namespace)
        capture_show()
    if capture.getvalue():outputs.insert(0,nbf.v4.new_output("stream",name="stdout",text=capture.getvalue()))
    cell.outputs=outputs;cell.execution_count=count
nb.metadata["execution_note"]="Code cells executed in-process with Python; stdout, HTML displays and figures captured."
nbf.write(nb,out)
print("Executed",out)
