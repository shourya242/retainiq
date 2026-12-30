# Model card — RetainIQ v0.2.0

## Intended use
Educational and technical portfolio demonstration of a human-reviewed customer-retention triage workflow. Given nine historical telecom service fields (the same definitions and observation period as the source), the classifier returns an estimated churn score and review flag. It does not recommend autonomous pricing, offers, or restrictions.

## Data and target
UCI Iranian Churn, DOI 10.24432/C5JW3Z, CC BY 4.0. 3,150 records, 495 churn events (15.71%). Features describe nine months of behavior, target is evaluated at month 12. Source includes 300 exact duplicate candidates. Identical input fingerprints are grouped in both CV and held-out split; there are 2,785 distinct input groups. No customer identifiers or date-level records are available, so chronological or entity-based validation beyond identical input profiles is not possible. Age, age group, status and customer-value score are excluded.

## Model and selection
Histogram gradient boosting, selected by training-only fivefold group-aware average precision against prior baseline, logistic regression, decision tree and random forest. F2 threshold selected from training-only out-of-fold predictions (0.14). Features: nine nonnegative integer raw predictors, three safe ratios. Holdout was fixed before selection. Post-selection diagnostics did not change the model or threshold.

## Evaluation
| Held-out metric | Estimate | Approximate 95% group-bootstrap interval |
|---|---:|---:|
| Average precision | 0.9427 | 0.8985–0.9754 |
| ROC-AUC | 0.9868 | 0.9763–0.9950 |
| Recall | 95.05% | 90.00–98.95% |
| Precision | 68.57% | 61.06–76.90% |
| Accuracy | 92.28% | — |
| F1 | 0.7967 | — |

635 rows, 101 churn events. TN=490, FP=44, FN=5, TP=96. 500 bootstrap replicates resampling distinct identical-input groups with replacement. Intervals are conditional on the fixed historical holdout and fitted model; they do not quantify transferability or retraining uncertainty. See evaluation.json for probability reliability bins and cohort support. The raw scores are not validated commercial probabilities.

## Model explanations and monitoring
Permutation importance and Tree SHAP reveal reliance on features, not causes. Single-feature reference substitution measures model sensitivity, not achievable intervention outcomes. PSI is an unlabeled distribution-change screening statistic; no automatic alert or retraining is triggered. Small samples create unreliable PSI and segment estimates.

## Risks and operational limits
No evidence of real-world benefit, external validation, prospective performance, or fairness. No currency revenue or intervention outcomes in data. No automated decision or contact. Uploaded data requires compatible feature definitions; a different dataset schema cannot be automatically mapped, and new batches are scored rather than used for training. Never use unknown pickle/joblib files. Public deployments should only accept non-confidential data; authentication, stronger resource control, model governance, and secure hosting are required for actual customer data.

## Model version
v0.2.0 keeps the original checkpoint classifier and threshold; adds validation, monitoring, uncertainty reporting, and optional constrained local language-model routing. AI-assisted implementation; explain, reproduce and review before presenting.
