# Bias Audit of a Hiring Algorithm Using IBM AI Fairness 360

## 1. Project Overview
This beginner-friendly Machine Learning case study implements an end-to-end algorithmic fairness audit on a binary hiring classification system (`0 = Rejected`, `1 = Selected`). Using **Scikit-learn**, **IBM AI Fairness 360 (AIF360)**, and **SHAP**, the project trains a Logistic Regression classifier without directly using demographic attributes as model inputs, audits whether proxy features and historical labels still introduce gender bias, applies pre-processing (**Reweighing**) and post-processing (**Equalized Odds Post-processing**) mitigation, and explains individual predictions using SHAP.

> **Educational Disclaimer**: This project is an academic fairness-auditing case study and is **not** intended for real-world employment or recruitment decisions.

---

## 2. Problem Statement
Removing protected attributes such as `Gender` from model training ("fairness through unawareness") often fails to eliminate algorithmic discrimination. When historical hiring labels or subjective features (such as `Interview_Score` or `Previous_Experience`) correlate with demographic groups, a classifier trained without `Gender` can still systematically disadvantage an unprivileged group. This project investigates how to measure, explain, and mitigate such disparities quantitatively.

---

## 3. Project Objectives
1. Train a clean, reproducible **Logistic Regression** baseline classifier for hiring decisions (`random_state=42`).
2. Audit demographic disparities across `Gender` (`Male` = privileged, `Female` = unprivileged as experimental assumptions).
3. Measure fairness using **Demographic Parity** (Statistical Parity Difference, Disparate Impact Ratio) and **Equalized Odds** (TPR Difference, FPR Difference, Equalized Odds Difference) via IBM AIF360.
4. Apply **Reweighing** (pre-processing on training data only) and **EqOddsPostprocessing** (post-processing fitted on validation data only) to mitigate bias.
5. Use **SHAP** (`LinearExplainer`) to explain global feature drivers and individual applicant predictions.
6. Compare predictive performance and fairness metrics across all three approaches on the exact same held-out test set.

---

## 4. Dataset Description and Source
### Dataset Investigation & Origin
Real-world employer hiring datasets containing both protected demographic attributes and actual hiring outcomes are generally unavailable publicly due to privacy, GDPR/EEOC compliance, and proprietary HR constraints. Common public benchmarks such as UCI Adult measure 1994 census income (`>$50K`) rather than hiring decisions, while public recruitment datasets such as the Utrecht Fairness Recruitment dataset are synthetic.

Accordingly, this project generates and documents a **controlled synthetic dataset** saved at `data/raw/synthetic_hiring_data.csv` (`2,512` raw rows including `12` injected duplicates and small realistic missing values; `2,500` clean unique records after preprocessing). It is explicitly documented as **synthetic** and is never misrepresented as real-world hiring data.

### Dataset Schema
| Column | Description |
| --- | --- |
| `Applicant_ID` | Unique anonymized identifier (`APP_0001` – `APP_2500`) |
| `Age` | Applicant age (21–58 years) |
| `Gender` | Demographic group (`Male`, `Female`) — kept for auditing, excluded from model inputs |
| `Education_Level` | Highest degree (`High School`, `Bachelor's`, `Master's`, `PhD`) |
| `Years_of_Experience` | Years of relevant professional experience |
| `Technical_Skills_Score` | Objective technical assessment score (0–100) |
| `Communication_Score` | Communication evaluation score (0–100) |
| `Interview_Score` | Subjective panel interview score (0–100; carries simulated historical proxy bias) |
| `Previous_Experience` | Prior relevant industry role indicator (`0` or `1`) |
| `Hiring_Decision` | Binary target label (`0 = Rejected`, `1 = Selected`) |

---

## 5. Technologies Used
- **Python 3.13**
- **Jupyter Notebook** (`jupyter`, `nbconvert`, `ipykernel`)
- **Pandas** & **NumPy** (data manipulation and synthetic data generation)
- **Matplotlib** & **Seaborn** (exploratory and comparative visualizations)
- **Scikit-learn** (`LogisticRegression`, `StandardScaler`, `train_test_split`, evaluation metrics)
- **IBM AI Fairness 360 (`aif360`)** (`BinaryLabelDataset`, `ClassificationMetric`, `Reweighing`, `EqOddsPostprocessing`)
- **SHAP** (`LinearExplainer`, beeswarm summary, global bar, and individual waterfall plots)

---

## 6. Project Structure
```text
Hiring-Bias-Audit/
│
├── data/
│   ├── raw/
│   │   └── synthetic_hiring_data.csv
│   └── processed/
│       ├── train_processed.csv
│       ├── val_processed.csv
│       ├── test_processed.csv
│       └── test_unscaled.csv
│
├── notebooks/
│   └── Hiring_Bias_Audit.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── fairness_analysis.py
│   ├── bias_mitigation.py
│   └── shap_explainability.py
│
├── outputs/
│   ├── visualizations/
│   ├── fairness_reports/
│   └── results/
│
├── run_pipeline.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 7. Installation Instructions
1. Navigate into the project directory:
   ```bash
   cd Hiring-Bias-Audit
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 8. How to Run the Project
### Option A: Run the End-to-End Python Pipeline
```bash
python run_pipeline.py
```
This script generates/loads the raw dataset, cleans and splits it (`60% Train / 20% Validation / 20% Test`), trains all models, runs AIF360 fairness audits, generates SHAP and comparison plots, and writes all CSV/JSON/Markdown outputs to `outputs/`.

### Option B: Explore or Re-execute the Jupyter Notebook
```bash
jupyter notebook notebooks/Hiring_Bias_Audit.ipynb
```
The notebook is pre-executed end-to-end across all 13 structured sections.

---

## 9. Fairness Metrics Explained
Using experimental assumptions (`Gender` as protected attribute, `Male` = privileged, `Female` = unprivileged):

- **Statistical Parity Difference (SPD)** $= P(\hat{Y}=1 \mid \text{Female}) - P(\hat{Y}=1 \mid \text{Male})$
  - *Ideal value*: `0.0`. Values below `-0.10` indicate substantially lower positive selection rates for the unprivileged group.
- **Disparate Impact Ratio (DI)** $= \frac{P(\hat{Y}=1 \mid \text{Female})}{P(\hat{Y}=1 \mid \text{Male})}$
  - *Ideal value*: `1.0`. Under the EEOC four-fifths rule, values `< 0.80` indicate potential adverse impact.
- **True Positive Rate Difference (TPRD)** $= \text{TPR}_{\text{Female}} - \text{TPR}_{\text{Male}}$
  - *Ideal value*: `0.0`. Negative values mean qualified Female candidates are selected at a lower rate than qualified Male candidates.
- **False Positive Rate Difference (FPRD)** $= \text{FPR}_{\text{Female}} - \text{FPR}_{\text{Male}}$
  - *Ideal value*: `0.0`. Measures disparity in incorrectly selecting unqualified candidates.
- **Equalized Odds Difference (EOD)** $= \max(|\text{TPRD}|, |\text{FPRD}|)$
  - *Ideal value*: `0.0`. Summarizes the worst-case disparity across TPR and FPR. *(Note: AIF360 0.6.1 `ClassificationMetric` provides `equalized_odds_difference()`, `ratio(cm.true_positive_rate)`, and `false_positive_rate_ratio()`, rather than a standalone `equalized_odds_ratio()` method.)*

---

## 10. Bias Mitigation Techniques
1. **Reweighing (Pre-processing — Training Data Only)**:
   `aif360.algorithms.preprocessing.Reweighing` assigns non-uniform instance weights to `(Gender, Hiring_Decision)` combinations in the training set so demographic and outcome pairings are balanced before fitting Logistic Regression. Validation and test sets remain completely unmodified.
2. **Equalized Odds Post-processing (Post-processing — Validation Data Only)**:
   `aif360.algorithms.postprocessing.EqOddsPostprocessing` fits randomized group-specific label adjustments strictly on validation true labels and validation predictions (zero test label leakage), then transforms test predictions to reduce TPR and FPR disparities.

---

## 11. SHAP Explainability
`shap.LinearExplainer` was applied to the Baseline Logistic Regression model (`n=500` test applicants).
- **Top Global Drivers (Mean |SHAP|)**:
  1. `Interview Score` (`0.8486`)
  2. `Technical Skills Score` (`0.6049`)
  3. `Previous Experience` (`0.2886`)
  4. `Education Level` (`0.2345`)
  5. `Years of Experience` (`0.2269`)
  6. `Communication Score` (`0.1564`)
  7. `Age` (`0.0783`)
- **Individual Applicant Insights**: Waterfall plots (saved in `outputs/visualizations/shap_waterfall_applicant_*.png`) show how borderline candidates with solid technical credentials (such as `APP_2461`, `P(Selected)=49.77%`) can be pushed below the selection threshold when subjective `Interview Score` pulls log-odds downward.
- *Disclaimer*: SHAP explains model behavior, not objective fairness, and does not itself remove bias.

---

## 12. Results and Comparative Analysis
All three models were evaluated on the exact same held-out Test set (`n = 500`):

| Model | Accuracy | Precision | Recall | F1-score | Demographic Parity Difference | Disparate Impact Ratio | Equalized Odds Difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.7460 | 0.7258 | 0.6398 | 0.6801 | -0.2019 | 0.5684 | 0.0932 |
| Reweighing | 0.7520 | 0.7277 | 0.6588 | 0.6915 | -0.0845 | 0.7998 | 0.0556 |
| Post-processing | 0.7120 | 0.6872 | 0.5829 | 0.6308 | -0.0790 | 0.8003 | 0.0410 |

### Group-wise Selection & Error Rates (Test Set)
- **Selection Rate (Male / Female)**:
  - Baseline: `0.4677` / `0.2658`
  - Reweighing: `0.4221` / `0.3376`
  - Post-processing: `0.3954` / `0.3165`
- **True Positive Rate (Male / Female)**:
  - Baseline: `0.6690` / `0.5758` (`TPRD = -0.0932`)
  - Reweighing: `0.6414` / `0.6970` (`TPRD = +0.0556`)
  - Post-processing: `0.5793` / `0.5909` (`TPRD = +0.0116`)
- **False Positive Rate (Male / Female)**:
  - Baseline: `0.2203` / `0.1462` (`FPRD = -0.0741`)
  - Reweighing: `0.1525` / `0.1988` (`FPRD = +0.0463`)
  - Post-processing: `0.1695` / `0.2105` (`FPRD = +0.0410`)

---

## 13. Key Findings
1. **Dropping `Gender` is not enough**: Even without `Gender` in the feature matrix, the Baseline model exhibited strong demographic disparity (`SPD = -0.2019`, `DI = 0.5684 < 0.80`) driven by proxy bias in `Interview_Score` and historical labels.
2. **Reweighing improved both fairness and predictive F1**: Reweighing cut `|SPD|` by more than half (`-0.2019` to `-0.0845`), raised Disparate Impact from `0.5684` to `0.7998`, reduced Equalized Odds Difference (`0.0932` to `0.0556`), and slightly improved test Accuracy (`0.7520`) and F1-score (`0.6915`).
3. **Post-processing minimized Equalized Odds Difference with a fairness-accuracy trade-off**: `EqOddsPostprocessing` achieved the lowest Equalized Odds Difference (`0.0410`, with `TPRD = 0.0116`) and passed the `0.80` Disparate Impact threshold (`0.8003`), while reducing Accuracy by `3.4` percentage points (`0.7460` to `0.7120`).

---

## 14. Limitations
- **Synthetic Data**: While designed with realistic qualification correlations and controlled bias, synthetic records simplify real-world hiring pipelines.
- **Binary Group Scope**: Fairness was audited only across binary `Gender` (`Male`/`Female`), without intersectional evaluation (e.g., `Age × Gender`).
- **Individual Consistency in Post-processing**: `EqOddsPostprocessing` uses probabilistic threshold/label adjustments across groups, meaning two applicants with similar scores may receive different outcomes near group boundaries.

---

## 15. Conclusion
This project demonstrates a complete, reproducible workflow for auditing hiring classifiers with **IBM AIF360** and **SHAP**. Combining group fairness metrics, leakage-free pre-processing/post-processing mitigation, and transparent feature attribution provides a practical framework for identifying hidden proxy bias and evaluating fairness-accuracy trade-offs responsibly.

