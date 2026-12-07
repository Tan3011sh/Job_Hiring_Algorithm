# Algorithmic Fairness Audit Report: Hiring Classification Model

## 1. Executive Summary
This report presents an educational bias audit of a Logistic Regression hiring classifier using **IBM AI Fairness 360 (AIF360)** and **SHAP**.

- **Dataset Origin**: Controlled **synthetic dataset** (`data/raw/synthetic_hiring_data.csv`), generated because real-world employer hiring records with demographic attributes and selection decisions are generally unavailable publicly due to privacy and legal compliance constraints.
- **Raw Dataset Shape**: 2512 rows x 10 columns (12 duplicate rows removed during preprocessing).
- **Protected Attribute Assumption**: `Gender` (`Male` = privileged group, `Female` = unprivileged group). These definitions are experimental assumptions for auditing rather than universal fairness norms.
- **Protected Attribute Exclusion**: `Gender` was **excluded** from model input features (`X_train`, `X_val`, `X_test`) to test whether proxy features (`Interview_Score`, `Previous_Experience`) and historical labels still produce demographic bias.

## 2. Comparative Performance & Fairness Table (Test Set, n=500)

| Model | Accuracy | Precision | Recall | F1-score | Demographic Parity Difference | Disparate Impact Ratio | Equalized Odds Difference | TPR Difference | FPR Difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.7460 | 0.7258 | 0.6398 | 0.6801 | -0.2019 | 0.5684 | 0.0932 | -0.0932 | -0.0741 |
| Reweighing | 0.7520 | 0.7277 | 0.6588 | 0.6915 | -0.0845 | 0.7998 | 0.0556 | 0.0556 | 0.0463 |
| Post-processing | 0.7120 | 0.6872 | 0.5829 | 0.6308 | -0.0790 | 0.8003 | 0.0410 | 0.0116 | 0.0410 |

## 3. Detailed Fairness Findings

### A. Baseline Model (Before Mitigation)
- **Selection Rates**: Male = `0.4677`, Female = `0.2658`
- **Statistical Parity Difference (SPD)**: `-0.2019` (Ideal: `0.0`; Concern: Yes — Female applicants are selected 20.2 percentage points less often).
- **Disparate Impact Ratio (DI)**: `0.5684` (Ideal: `1.0`; Concern: Yes — below the 0.80 four-fifths rule threshold).
- **TPR / FPR Differences**: TPRD = `-0.0932`, FPRD = `-0.0741`, Equalized Odds Difference = `0.0932`.

### B. Reweighing (Pre-processing on Training Set Only)
- **Effect**: Assigns higher training weights to underrepresented `(Female, Selected)` and `(Male, Rejected)` pairs without modifying validation or test data.
- **Disparate Impact Ratio** improved from `0.5684` to `0.7998`.
- **Statistical Parity Difference** moved from `-0.2019` to `-0.0845`.
- **Equalized Odds Difference** improved from `0.0932` to `0.0556`.

### C. Equalized Odds Post-processing (Fitted on Validation Set Only)
- **Effect**: Adjusts predicted binary decisions across demographic groups using validation predictions and validation true labels (zero test label leakage).
- **Equalized Odds Difference** dropped from `0.0932` to `0.0410`.
- **TPR Difference** narrowed from `-0.0932` to `0.0116`, and **FPR Difference** shifted from `-0.0741` to `0.0410`.
- **Disparate Impact Ratio** improved from `0.5684` to `0.8003` (passing the `0.80` four-fifths benchmark), with a modest drop in overall accuracy illustrating the classic fairness-accuracy trade-off.

## 4. SHAP Global & Local Explainability

### Mean |SHAP| Feature Importance (Baseline Model)
| Feature | Mean_Abs_SHAP |
| --- | --- |
| Interview Score | 0.8486 |
| Technical Skills Score | 0.6049 |
| Previous Experience | 0.2886 |
| Education Level | 0.2345 |
| Years of Experience | 0.2269 |
| Communication Score | 0.1564 |
| Age | 0.0783 |

### Representative Individual Applicant Explanations
- **APP_1040**: Applicant APP_1040: Predicted=Selected (P(Selected)=98.80%, Actual=Selected). Main factors pushing toward Selection: Interview Score (value=93.8, SHAP=+2.80), Technical Skills Score (value=86.6, SHAP=+0.90), Education Level (value=3.0, SHAP=+0.53). Main factors pushing toward Rejection: Age (value=41.0, SHAP=-0.11).
- **APP_2461**: Applicant APP_2461: Predicted=Rejected (P(Selected)=49.77%, Actual=Selected). Main factors pushing toward Selection: Previous Experience (value=1.0, SHAP=+0.21), Education Level (value=2.0, SHAP=+0.19), Technical Skills Score (value=74.9, SHAP=+0.14). Main factors pushing toward Rejection: Interview Score (value=64.7, SHAP=-0.09), Age (value=39.0, SHAP=-0.08), Communication Score (value=70.5, SHAP=-0.03).
- **APP_2045**: Applicant APP_2045: Predicted=Selected (P(Selected)=97.08%, Actual=Selected). Main factors pushing toward Selection: Technical Skills Score (value=100.0, SHAP=+1.77), Interview Score (value=81.1, SHAP=+1.54), Years of Experience (value=15.5, SHAP=+0.55). Main factors pushing toward Rejection: Age (value=46.0, SHAP=-0.18), Education Level (value=1.0, SHAP=-0.15).

*Note: SHAP explains how the trained classifier uses its input features; it does not determine whether a hiring outcome is ethically fair or remove bias by itself.*

## 5. Limitations
1. The dataset is synthetic and designed for educational demonstration; real hiring pipelines involve unstructured resumes, multi-stage reviews, and complex institutional factors.
2. Auditing focused on binary gender (`Male`/`Female`) and did not address intersectional attributes (e.g., Age x Gender).
3. Post-processing (`EqOddsPostprocessing`) introduces probabilistic label flips to satisfy group parity constraints, which raises consistency considerations for individual applicants.
