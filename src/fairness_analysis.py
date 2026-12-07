"""
Fairness Analysis Module Using IBM AI Fairness 360 (AIF360)
===========================================================

Builds AIF360 BinaryLabelDataset objects and computes group fairness metrics
via AIF360's ClassificationMetric:
- Demographic Parity: Statistical Parity Difference, Disparate Impact Ratio,
  and group-wise selection rates.
- Equalized Odds: True Positive Rate Difference, False Positive Rate Difference,
  Equalized Odds Difference, and group-wise TPR/FPR.

Experimental assumption:
- Protected attribute: Gender (`Gender_Protected`)
- Privileged group  : Male (`Gender_Protected = 1.0`)
- Unprivileged group: Female (`Gender_Protected = 0.0`)
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric


PRIVILEGED_GROUPS = [{"Gender_Protected": 1.0}]
UNPRIVILEGED_GROUPS = [{"Gender_Protected": 0.0}]


def build_aif360_dataset(X, y, protected_attr, y_pred=None, y_prob=None):
    """
    Convert feature DataFrame, labels, and protected attribute into an
    AIF360 BinaryLabelDataset.
    """
    df = X.copy().reset_index(drop=True)
    df["Gender_Protected"] = pd.Series(protected_attr).astype(float).values
    labels = pd.Series(y).astype(float).values if y_pred is None else pd.Series(y_pred).astype(float).values
    df["Hiring_Decision"] = labels

    bld = BinaryLabelDataset(
        df=df,
        label_names=["Hiring_Decision"],
        protected_attribute_names=["Gender_Protected"],
        favorable_label=1.0,
        unfavorable_label=0.0,
    )

    if y_prob is not None:
        bld.scores = np.asarray(y_prob, dtype=float).reshape(-1, 1)

    return bld


def compute_fairness_metrics(dataset_true, dataset_pred):
    """
    Compute Demographic Parity and Equalized Odds metrics using AIF360's
    ClassificationMetric.
    """
    cm = ClassificationMetric(
        dataset_true,
        dataset_pred,
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS,
    )

    spd = float(cm.statistical_parity_difference())
    di = float(cm.disparate_impact())
    sel_priv = float(cm.selection_rate(privileged=True))
    sel_unpriv = float(cm.selection_rate(privileged=False))

    tprd = float(cm.true_positive_rate_difference())
    fprd = float(cm.false_positive_rate_difference())
    eod = float(cm.equalized_odds_difference())
    tpr_priv = float(cm.true_positive_rate(privileged=True))
    tpr_unpriv = float(cm.true_positive_rate(privileged=False))
    fpr_priv = float(cm.false_positive_rate(privileged=True))
    fpr_unpriv = float(cm.false_positive_rate(privileged=False))

    # Supporting AIF360 rate ratios (AIF360 0.6.1 does not implement a single
    # equalized_odds_ratio method, so we compute TPR ratio and FPR ratio via AIF360).
    tpr_ratio = float(cm.ratio(cm.true_positive_rate))
    fpr_ratio = float(cm.false_positive_rate_ratio())

    return {
        "Selection_Rate_Male": sel_priv,
        "Selection_Rate_Female": sel_unpriv,
        "Demographic_Parity_Difference": spd,
        "Disparate_Impact_Ratio": di,
        "TPR_Male": tpr_priv,
        "TPR_Female": tpr_unpriv,
        "FPR_Male": fpr_priv,
        "FPR_Female": fpr_unpriv,
        "True_Positive_Rate_Difference": tprd,
        "False_Positive_Rate_Difference": fprd,
        "Equalized_Odds_Difference": eod,
        "TPR_Ratio": tpr_ratio,
        "FPR_Ratio": fpr_ratio,
    }


def assess_fairness_concerns(metrics):
    """
    Assess whether observed fairness metrics indicate a potential fairness concern
    against standard heuristic thresholds (e.g., |SPD| > 0.10, DI < 0.80 or DI > 1.25,
    |EOD| > 0.10).
    """
    spd = metrics["Demographic_Parity_Difference"]
    di = metrics["Disparate_Impact_Ratio"]
    eod = metrics["Equalized_Odds_Difference"]

    return {
        "Demographic_Parity_Concern": bool(abs(spd) > 0.10),
        "Disparate_Impact_Concern": bool(di < 0.80 or di > 1.25),
        "Equalized_Odds_Concern": bool(abs(eod) > 0.10),
    }


def save_fairness_metrics(metrics, model_label, output_dir):
    """Save fairness metrics for a model to JSON and CSV in outputs/fairness_reports/."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    slug = model_label.lower().replace(" ", "_").replace("-", "_")
    concerns = assess_fairness_concerns(metrics)
    payload = {
        "model": model_label,
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
        "concerns": concerns,
    }

    with open(output_dir / f"fairness_{slug}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    df_row = pd.DataFrame([{"Model": model_label, **{k: round(v, 4) for k, v in metrics.items()}}])
    df_row.to_csv(output_dir / f"fairness_{slug}.csv", index=False)

