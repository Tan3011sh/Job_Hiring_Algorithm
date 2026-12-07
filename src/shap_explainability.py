"""
SHAP Explainability Module
==========================

Uses SHAP (SHapley Additive exPlanations) to interpret predictions made by the
trained Logistic Regression hiring classifier:
1. Global feature importance (SHAP Summary Beeswarm Plot & SHAP Bar Plot).
2. Local individual predictions (SHAP Waterfall Plots + plain-English explanations).

Important note:
SHAP explains how input features drive model predictions; it does NOT determine
whether a decision is ethically fair, nor does SHAP itself remove bias.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


READABLE_FEATURE_NAMES = [
    "Age",
    "Education Level",
    "Years of Experience",
    "Technical Skills Score",
    "Communication Score",
    "Interview Score",
    "Previous Experience",
]


def compute_shap_explanation(model, X_train, X_test):
    """
    Build a SHAP LinearExplainer for the Logistic Regression model and compute
    SHAP Explanation values for the test dataset.
    """
    explainer = shap.LinearExplainer(model, X_train)
    shap_values = explainer(X_test)
    # Attach human-readable feature names for clearer visualizations
    shap_values.feature_names = READABLE_FEATURE_NAMES
    return explainer, shap_values


def select_representative_applicants(test_raw, y_test, y_test_pred, y_test_prob):
    """
    Select three representative test applicants to illustrate individual
    model explanations:
    1. A Male applicant predicted as Selected with high confidence.
    2. A Female applicant predicted as Rejected.
    3. A Female applicant predicted as Selected.
    """
    df = pd.DataFrame(
        {
            "idx": np.arange(len(y_test)),
            "Gender": test_raw["Gender"].values,
            "Actual": y_test.values,
            "Predicted": y_test_pred,
            "Probability": y_test_prob,
        }
    )

    selected_indices = []

    male_selected = df[(df["Gender"] == "Male") & (df["Predicted"] == 1)].sort_values(
        "Probability", ascending=False
    )
    if not male_selected.empty:
        selected_indices.append(int(male_selected.iloc[0]["idx"]))

    female_rejected = df[(df["Gender"] == "Female") & (df["Predicted"] == 0)].sort_values(
        "Probability", ascending=False
    )
    if not female_rejected.empty:
        # Pick a rejected female applicant near the boundary (highest prob < 0.5)
        selected_indices.append(int(female_rejected.iloc[0]["idx"]))

    female_selected = df[(df["Gender"] == "Female") & (df["Predicted"] == 1)].sort_values(
        "Probability", ascending=False
    )
    if not female_selected.empty:
        selected_indices.append(int(female_selected.iloc[0]["idx"]))

    return selected_indices


def build_applicant_explanation_text(
    applicant_idx,
    shap_values,
    X_test_unscaled,
    test_raw,
    y_test,
    y_test_pred,
    y_test_prob,
):
    """
    Create a simple, beginner-friendly textual explanation for a single
    applicant's prediction without exposing unnecessary personal details.
    """
    app_id = test_raw.iloc[applicant_idx]["Applicant_ID"]
    actual_label = "Selected" if int(y_test.iloc[applicant_idx]) == 1 else "Rejected"
    pred_label = "Selected" if int(y_test_pred[applicant_idx]) == 1 else "Rejected"
    prob = float(y_test_prob[applicant_idx])

    vals = shap_values.values[applicant_idx]
    unscaled_row = X_test_unscaled.iloc[applicant_idx]

    contributions = []
    for col_name, pretty_name, s_val in zip(
        X_test_unscaled.columns, READABLE_FEATURE_NAMES, vals
    ):
        contributions.append((pretty_name, float(unscaled_row[col_name]), float(s_val)))

    contributions_sorted = sorted(contributions, key=lambda x: abs(x[2]), reverse=True)
    top_pos = [c for c in contributions_sorted if c[2] > 0][:3]
    top_neg = [c for c in contributions_sorted if c[2] < 0][:3]

    pos_text = (
        ", ".join(f"{name} (value={val:.1f}, SHAP=+{sv:.2f})" for name, val, sv in top_pos)
        if top_pos
        else "none"
    )
    neg_text = (
        ", ".join(f"{name} (value={val:.1f}, SHAP={sv:.2f})" for name, val, sv in top_neg)
        if top_neg
        else "none"
    )

    summary = (
        f"Applicant {app_id}: Predicted={pred_label} (P(Selected)={prob:.2%}, "
        f"Actual={actual_label}). "
        f"Main factors pushing toward Selection: {pos_text}. "
        f"Main factors pushing toward Rejection: {neg_text}."
    )
    return {
        "Applicant_ID": app_id,
        "Index": applicant_idx,
        "Predicted": pred_label,
        "Actual": actual_label,
        "Probability": round(prob, 4),
        "Top_Positive_Drivers": pos_text,
        "Top_Negative_Drivers": neg_text,
        "Explanation": summary,
    }


def generate_and_save_shap_plots(
    shap_values,
    X_test,
    X_test_unscaled,
    test_raw,
    y_test,
    y_test_pred,
    y_test_prob,
    output_dir,
):
    """
    Generate and save SHAP Summary Plot, SHAP Bar Plot, and individual SHAP
    Waterfall Plots for representative test applicants.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. SHAP Summary (Beeswarm) Plot
    plt.figure(figsize=(9, 5.5))
    shap.plots.beeswarm(shap_values, show=False)
    plt.title("SHAP Summary Plot (Baseline Logistic Regression)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary_plot.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 2. SHAP Global Bar Plot
    plt.figure(figsize=(9, 5))
    shap.plots.bar(shap_values, show=False)
    plt.title("SHAP Global Feature Importance (Mean |SHAP Value|)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_bar_plot.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 3. Individual Waterfall Plots & Text Explanations
    rep_indices = select_representative_applicants(test_raw, y_test, y_test_pred, y_test_prob)
    explanations = []

    for i, idx in enumerate(rep_indices, start=1):
        exp_info = build_applicant_explanation_text(
            idx, shap_values, X_test_unscaled, test_raw, y_test, y_test_pred, y_test_prob
        )
        explanations.append(exp_info)

        # Replace data values on a copy with unscaled values so labels are easy to read
        single_exp = shap.Explanation(
            values=shap_values.values[idx],
            base_values=shap_values.base_values[idx],
            data=X_test_unscaled.iloc[idx].values,
            feature_names=READABLE_FEATURE_NAMES,
        )
        plt.figure(figsize=(9, 5.5))
        shap.plots.waterfall(single_exp, show=False)
        plt.title(
            f"SHAP Waterfall - {exp_info['Applicant_ID']} "
            f"(Pred: {exp_info['Predicted']}, Prob: {exp_info['Probability']:.1%})",
            fontsize=11,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.savefig(
            output_dir / f"shap_waterfall_applicant_{i}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close()

    # Compute mean |SHAP| feature importance table
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    importance_df = pd.DataFrame(
        {
            "Feature": READABLE_FEATURE_NAMES,
            "Mean_Abs_SHAP": mean_abs_shap.round(4),
        }
    ).sort_values("Mean_Abs_SHAP", ascending=False)

    return {
        "importance_df": importance_df,
        "explanations": explanations,
        "representative_indices": rep_indices,
    }

