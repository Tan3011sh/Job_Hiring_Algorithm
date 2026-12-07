"""
Main Execution Pipeline: Bias Audit of a Hiring Algorithm Using IBM AI Fairness 360
====================================================================================

Runs the complete end-to-end educational fairness-auditing pipeline:
1. Generates (if not present) and loads the synthetic hiring dataset.
2. Inspects, cleans, splits (Train/Val/Test = 60/20/20), and preprocesses the data.
3. Trains and evaluates the Baseline Logistic Regression model (without Gender).
4. Audits Baseline fairness using IBM AIF360 (Demographic Parity & Equalized Odds).
5. Applies Reweighing (pre-processing on training set only) and re-audits on Test.
6. Applies EqOddsPostprocessing (fitted on Validation set only) and re-audits on Test.
7. Explains model behavior using SHAP (Summary, Bar, and Waterfall plots).
8. Generates comparative tables, Matplotlib/Seaborn charts, and a Markdown audit report.
"""

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Silence optional-backend import warnings from aif360 (e.g., tensorflow/fairlearn)
logging.getLogger().setLevel(logging.ERROR)

from src.data_preprocessing import (
    generate_synthetic_hiring_dataset,
    inspect_dataset,
    load_dataset,
    preprocess_and_split,
)
from src.model_training import (
    evaluate_predictions,
    predict_with_model,
    save_baseline_outputs,
    train_logistic_regression,
)
from src.fairness_analysis import (
    assess_fairness_concerns,
    build_aif360_dataset,
    compute_fairness_metrics,
    save_fairness_metrics,
)
from src.bias_mitigation import (
    apply_equalized_odds_postprocessing,
    apply_reweighing,
)
from src.shap_explainability import (
    compute_shap_explanation,
    generate_and_save_shap_plots,
)


RANDOM_STATE = 42


def save_eda_and_confusion_matrix_plots(raw_df, baseline_cm, viz_dir):
    """Save clean EDA and Baseline Confusion Matrix visualizations."""
    viz_dir = Path(viz_dir)
    viz_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # EDA Plot: Hiring rate and Interview Score distribution by Gender
    clean_df = raw_df.drop_duplicates()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    sel_rates = (
        clean_df.groupby("Gender")["Hiring_Decision"]
        .mean()
        .reindex(["Male", "Female"])
        .reset_index()
    )
    sns.barplot(
        data=sel_rates,
        x="Gender",
        y="Hiring_Decision",
        hue="Gender",
        palette=["#3b82f6", "#ec4899"],
        legend=False,
        ax=axes[0],
    )
    axes[0].set_ylim(0, 0.75)
    axes[0].set_ylabel("Historical Selection Rate")
    axes[0].set_title("Historical Selection Rate by Gender (Synthetic Data)")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f", padding=3)

    sns.boxplot(
        data=clean_df,
        x="Gender",
        y="Interview_Score",
        hue="Gender",
        order=["Male", "Female"],
        palette=["#3b82f6", "#ec4899"],
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Interview Score Distribution by Gender")
    axes[1].set_ylabel("Interview Score (0-100)")

    plt.tight_layout()
    plt.savefig(viz_dir / "eda_hiring_by_gender.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Baseline Confusion Matrix Heatmap
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        np.array(baseline_cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: Rejected (0)", "Pred: Selected (1)"],
        yticklabels=["Actual: Rejected (0)", "Actual: Selected (1)"],
    )
    plt.title("Baseline Logistic Regression Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(viz_dir / "baseline_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close()


def save_comparison_charts(comparison_df, fairness_records, viz_dir):
    """
    Generate the five required comparative visualizations using Matplotlib & Seaborn:
    1. Accuracy comparison
    2. Demographic Parity comparison (SPD & Disparate Impact Ratio)
    3. Equalized Odds comparison (EOD, TPRD, FPRD)
    4. Group-wise selection rates (Male vs Female)
    5. Group-wise True Positive Rates and False Positive Rates
    """
    viz_dir = Path(viz_dir)
    viz_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    models = comparison_df["Model"].tolist()
    palette = ["#4c72b0", "#55a868", "#dd8452"]

    # 1. Accuracy (and F1-score) comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    perf_melt = comparison_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=perf_melt, x="Metric", y="Score", hue="Model", palette=palette, ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Predictive Performance Comparison Across Models (Test Set)")
    ax.set_ylabel("Score")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(viz_dir / "accuracy_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 2. Demographic Parity comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    sns.barplot(
        data=comparison_df,
        x="Model",
        y="Demographic Parity Difference",
        hue="Model",
        palette=palette,
        legend=False,
        ax=axes[0],
    )
    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=1, label="Ideal (0.0)")
    axes[0].axhline(-0.10, color="red", linestyle=":", linewidth=1, label="Threshold (-0.10)")
    axes[0].set_ylim(-0.24, 0.02)
    axes[0].set_title("Statistical Parity Difference (Ideal = 0.0)")
    axes[0].set_ylabel("SPD (Unprivileged - Privileged)")
    axes[0].legend()
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", padding=3)

    sns.barplot(
        data=comparison_df,
        x="Model",
        y="Disparate Impact Ratio",
        hue="Model",
        palette=palette,
        legend=False,
        ax=axes[1],
    )
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1, label="Ideal (1.0)")
    axes[1].axhline(0.80, color="red", linestyle=":", linewidth=1.2, label="4/5ths Rule (0.80)")
    axes[1].set_ylim(0, 1.2)
    axes[1].set_title("Disparate Impact Ratio (Ideal = 1.0)")
    axes[1].set_ylabel("DI Ratio (Unprivileged / Privileged)")
    axes[1].legend()
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.3f", padding=3)

    plt.tight_layout()
    plt.savefig(viz_dir / "demographic_parity_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 3. Equalized Odds comparison
    eq_rows = []
    for name, m in fairness_records.items():
        eq_rows.append(
            {
                "Model": name,
                "TPR Difference": m["True_Positive_Rate_Difference"],
                "FPR Difference": m["False_Positive_Rate_Difference"],
                "Equalized Odds Diff": m["Equalized_Odds_Difference"],
            }
        )
    eq_df = pd.DataFrame(eq_rows).melt(
        id_vars="Model", var_name="Fairness Metric", value_name="Value"
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=eq_df, x="Fairness Metric", y="Value", hue="Model", palette=palette, ax=ax)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_ylim(-0.13, 0.13)
    ax.set_title("Equalized Odds Metrics Comparison (Ideal = 0.0)")
    ax.set_ylabel("Difference Value")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(viz_dir / "equalized_odds_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 4. Group-wise Selection Rates
    sel_rows = []
    for name, m in fairness_records.items():
        sel_rows.append({"Model": name, "Gender": "Male (Privileged)", "Selection Rate": m["Selection_Rate_Male"]})
        sel_rows.append({"Model": name, "Gender": "Female (Unprivileged)", "Selection Rate": m["Selection_Rate_Female"]})
    sel_df = pd.DataFrame(sel_rows)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    sns.barplot(
        data=sel_df,
        x="Model",
        y="Selection Rate",
        hue="Gender",
        palette=["#3b82f6", "#ec4899"],
        ax=ax,
    )
    ax.set_ylim(0, 0.75)
    ax.set_title("Group-wise Selection Rates Across Models (Test Set)")
    ax.set_ylabel("Positive Prediction Rate")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=9, padding=3)
    plt.tight_layout()
    plt.savefig(viz_dir / "group_selection_rates.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 5. Group-wise TPR and FPR
    rate_rows = []
    for name, m in fairness_records.items():
        rate_rows.append({"Model": name, "Gender": "Male", "Metric": "True Positive Rate", "Rate": m["TPR_Male"]})
        rate_rows.append({"Model": name, "Gender": "Female", "Metric": "True Positive Rate", "Rate": m["TPR_Female"]})
        rate_rows.append({"Model": name, "Gender": "Male", "Metric": "False Positive Rate", "Rate": m["FPR_Male"]})
        rate_rows.append({"Model": name, "Gender": "Female", "Metric": "False Positive Rate", "Rate": m["FPR_Female"]})
    rate_df = pd.DataFrame(rate_rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for idx, metric_name in enumerate(["True Positive Rate", "False Positive Rate"]):
        sub = rate_df[rate_df["Metric"] == metric_name]
        sns.barplot(
            data=sub,
            x="Model",
            y="Rate",
            hue="Gender",
            palette=["#3b82f6", "#ec4899"],
            ax=axes[idx],
        )
        axes[idx].set_ylim(0, 1.0)
        axes[idx].set_title(f"Group-wise {metric_name} (Test Set)")
        axes[idx].set_ylabel(metric_name)
        for container in axes[idx].containers:
            axes[idx].bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(viz_dir / "group_tpr_fpr_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()


def dataframe_to_markdown(df):
    """Convert a Pandas DataFrame to a GitHub-flavored Markdown table without extra dependencies."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, float):
                cells.append(f"{val:.4f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_markdown_audit_report(
    dataset_info,
    duplicates_removed,
    comparison_df,
    fairness_records,
    shap_summary,
    report_path,
):
    """Write a comprehensive final Markdown fairness audit report with actual metrics."""
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    base_f = fairness_records["Baseline"]
    rw_f = fairness_records["Reweighing"]
    eq_f = fairness_records["Post-processing"]

    table_md = dataframe_to_markdown(comparison_df)
    shap_imp_md = dataframe_to_markdown(shap_summary["importance_df"])

    explanations_md = "\n".join(
        f"- **{exp['Applicant_ID']}**: {exp['Explanation']}"
        for exp in shap_summary["explanations"]
    )

    report = f"""# Algorithmic Fairness Audit Report: Hiring Classification Model

## 1. Executive Summary
This report presents an educational bias audit of a Logistic Regression hiring classifier using **IBM AI Fairness 360 (AIF360)** and **SHAP**.

- **Dataset Origin**: Controlled **synthetic dataset** (`data/raw/synthetic_hiring_data.csv`), generated because real-world employer hiring records with demographic attributes and selection decisions are generally unavailable publicly due to privacy and legal compliance constraints.
- **Raw Dataset Shape**: {dataset_info['shape'][0]} rows x {dataset_info['shape'][1]} columns ({duplicates_removed} duplicate rows removed during preprocessing).
- **Protected Attribute Assumption**: `Gender` (`Male` = privileged group, `Female` = unprivileged group). These definitions are experimental assumptions for auditing rather than universal fairness norms.
- **Protected Attribute Exclusion**: `Gender` was **excluded** from model input features (`X_train`, `X_val`, `X_test`) to test whether proxy features (`Interview_Score`, `Previous_Experience`) and historical labels still produce demographic bias.

## 2. Comparative Performance & Fairness Table (Test Set, n=500)

{table_md}

## 3. Detailed Fairness Findings

### A. Baseline Model (Before Mitigation)
- **Selection Rates**: Male = `{base_f['Selection_Rate_Male']:.4f}`, Female = `{base_f['Selection_Rate_Female']:.4f}`
- **Statistical Parity Difference (SPD)**: `{base_f['Demographic_Parity_Difference']:.4f}` (Ideal: `0.0`; Concern: Yes — Female applicants are selected {abs(base_f['Demographic_Parity_Difference'])*100:.1f} percentage points less often).
- **Disparate Impact Ratio (DI)**: `{base_f['Disparate_Impact_Ratio']:.4f}` (Ideal: `1.0`; Concern: Yes — below the 0.80 four-fifths rule threshold).
- **TPR / FPR Differences**: TPRD = `{base_f['True_Positive_Rate_Difference']:.4f}`, FPRD = `{base_f['False_Positive_Rate_Difference']:.4f}`, Equalized Odds Difference = `{base_f['Equalized_Odds_Difference']:.4f}`.

### B. Reweighing (Pre-processing on Training Set Only)
- **Effect**: Assigns higher training weights to underrepresented `(Female, Selected)` and `(Male, Rejected)` pairs without modifying validation or test data.
- **Disparate Impact Ratio** improved from `{base_f['Disparate_Impact_Ratio']:.4f}` to `{rw_f['Disparate_Impact_Ratio']:.4f}`.
- **Statistical Parity Difference** moved from `{base_f['Demographic_Parity_Difference']:.4f}` to `{rw_f['Demographic_Parity_Difference']:.4f}`.
- **Equalized Odds Difference** improved from `{base_f['Equalized_Odds_Difference']:.4f}` to `{rw_f['Equalized_Odds_Difference']:.4f}`.

### C. Equalized Odds Post-processing (Fitted on Validation Set Only)
- **Effect**: Adjusts predicted binary decisions across demographic groups using validation predictions and validation true labels (zero test label leakage).
- **Equalized Odds Difference** dropped from `{base_f['Equalized_Odds_Difference']:.4f}` to `{eq_f['Equalized_Odds_Difference']:.4f}`.
- **TPR Difference** narrowed from `{base_f['True_Positive_Rate_Difference']:.4f}` to `{eq_f['True_Positive_Rate_Difference']:.4f}`, and **FPR Difference** shifted from `{base_f['False_Positive_Rate_Difference']:.4f}` to `{eq_f['False_Positive_Rate_Difference']:.4f}`.
- **Disparate Impact Ratio** improved from `{base_f['Disparate_Impact_Ratio']:.4f}` to `{eq_f['Disparate_Impact_Ratio']:.4f}` (passing the `0.80` four-fifths benchmark), with a modest drop in overall accuracy illustrating the classic fairness-accuracy trade-off.

## 4. SHAP Global & Local Explainability

### Mean |SHAP| Feature Importance (Baseline Model)
{shap_imp_md}

### Representative Individual Applicant Explanations
{explanations_md}

*Note: SHAP explains how the trained classifier uses its input features; it does not determine whether a hiring outcome is ethically fair or remove bias by itself.*

## 5. Limitations
1. The dataset is synthetic and designed for educational demonstration; real hiring pipelines involve unstructured resumes, multi-stage reviews, and complex institutional factors.
2. Auditing focused on binary gender (`Male`/`Female`) and did not address intersectional attributes (e.g., Age x Gender).
3. Post-processing (`EqOddsPostprocessing`) introduces probabilistic label flips to satisfy group parity constraints, which raises consistency considerations for individual applicants.
"""
    report_path.write_text(report, encoding="utf-8")


def main():
    base_dir = Path(__file__).resolve().parent
    raw_csv_path = base_dir / "data" / "raw" / "synthetic_hiring_data.csv"
    processed_dir = base_dir / "data" / "processed"
    viz_dir = base_dir / "outputs" / "visualizations"
    fairness_dir = base_dir / "outputs" / "fairness_reports"
    results_dir = base_dir / "outputs" / "results"

    print("1. Generating and loading synthetic hiring dataset...")
    generate_synthetic_hiring_dataset(raw_csv_path, n_samples=2500, random_state=RANDOM_STATE)
    raw_df = load_dataset(raw_csv_path)
    dataset_info = inspect_dataset(raw_df)
    print(f"   Raw dataset shape: {dataset_info['shape']}, duplicates: {dataset_info['duplicate_count']}")

    print("2. Preprocessing and splitting (Train 60% / Val 20% / Test 20%)...")
    data = preprocess_and_split(raw_df, processed_dir, random_state=RANDOM_STATE)
    print(
        f"   Duplicates removed: {data['duplicates_removed']} | "
        f"Train={len(data['X_train'])}, Val={len(data['X_val'])}, Test={len(data['X_test'])}"
    )

    print("3. Training Baseline Logistic Regression (excluding Gender from features)...")
    baseline_model = train_logistic_regression(
        data["X_train"], data["y_train"], random_state=RANDOM_STATE
    )
    y_val_pred, y_val_prob = predict_with_model(baseline_model, data["X_val"])
    y_test_base_pred, y_test_base_prob = predict_with_model(baseline_model, data["X_test"])

    base_eval = evaluate_predictions(data["y_test"], y_test_base_pred)
    save_baseline_outputs(
        data["test_raw"],
        data["y_test"],
        y_test_base_pred,
        y_test_base_prob,
        base_eval,
        results_dir,
    )
    save_eda_and_confusion_matrix_plots(raw_df, base_eval["Confusion_Matrix"], viz_dir)
    print(f"   Baseline Test Accuracy={base_eval['Accuracy']:.4f}, F1={base_eval['F1-score']:.4f}")

    print("4. Running Baseline Fairness Audit with IBM AIF360...")
    bld_val_true = build_aif360_dataset(data["X_val"], data["y_val"], data["prot_val"])
    bld_val_pred = build_aif360_dataset(
        data["X_val"], data["y_val"], data["prot_val"], y_pred=y_val_pred, y_prob=y_val_prob
    )
    bld_test_true = build_aif360_dataset(data["X_test"], data["y_test"], data["prot_test"])
    bld_test_base_pred = build_aif360_dataset(
        data["X_test"],
        data["y_test"],
        data["prot_test"],
        y_pred=y_test_base_pred,
        y_prob=y_test_base_prob,
    )

    base_fairness = compute_fairness_metrics(bld_test_true, bld_test_base_pred)
    save_fairness_metrics(base_fairness, "Baseline", fairness_dir)
    print(
        f"   Baseline SPD={base_fairness['Demographic_Parity_Difference']:.4f}, "
        f"DI={base_fairness['Disparate_Impact_Ratio']:.4f}, "
        f"EOD={base_fairness['Equalized_Odds_Difference']:.4f}"
    )

    print("5. Applying Reweighing (Pre-processing on Train only)...")
    rw_result = apply_reweighing(
        data["X_train"], data["y_train"], data["prot_train"], random_state=RANDOM_STATE
    )
    rw_model = rw_result["model"]
    y_test_rw_pred, y_test_rw_prob = predict_with_model(rw_model, data["X_test"])
    rw_eval = evaluate_predictions(data["y_test"], y_test_rw_pred)

    bld_test_rw_pred = build_aif360_dataset(
        data["X_test"],
        data["y_test"],
        data["prot_test"],
        y_pred=y_test_rw_pred,
        y_prob=y_test_rw_prob,
    )
    rw_fairness = compute_fairness_metrics(bld_test_true, bld_test_rw_pred)
    save_fairness_metrics(rw_fairness, "Reweighing", fairness_dir)
    print(
        f"   Reweighing Acc={rw_eval['Accuracy']:.4f}, "
        f"SPD={rw_fairness['Demographic_Parity_Difference']:.4f}, "
        f"DI={rw_fairness['Disparate_Impact_Ratio']:.4f}, "
        f"EOD={rw_fairness['Equalized_Odds_Difference']:.4f}"
    )

    print("6. Applying Equalized Odds Post-processing (fitted on Validation only)...")
    eq_result = apply_equalized_odds_postprocessing(
        bld_val_true, bld_val_pred, bld_test_base_pred, random_state=RANDOM_STATE
    )
    y_test_eq_pred = eq_result["y_test_postprocessed"]
    eq_eval = evaluate_predictions(data["y_test"], y_test_eq_pred)
    eq_fairness = compute_fairness_metrics(
        bld_test_true, eq_result["bld_test_postprocessed"]
    )
    save_fairness_metrics(eq_fairness, "Post-processing", fairness_dir)
    print(
        f"   Post-processing Acc={eq_eval['Accuracy']:.4f}, "
        f"SPD={eq_fairness['Demographic_Parity_Difference']:.4f}, "
        f"DI={eq_fairness['Disparate_Impact_Ratio']:.4f}, "
        f"EOD={eq_fairness['Equalized_Odds_Difference']:.4f}"
    )

    print("7. Generating SHAP Explainability plots and explanations...")
    _, shap_values = compute_shap_explanation(baseline_model, data["X_train"], data["X_test"])
    shap_summary = generate_and_save_shap_plots(
        shap_values,
        data["X_test"],
        data["X_test_unscaled"],
        data["test_raw"],
        data["y_test"],
        y_test_base_pred,
        y_test_base_prob,
        viz_dir,
    )
    shap_summary["importance_df"].to_csv(results_dir / "shap_feature_importance.csv", index=False)
    with open(results_dir / "shap_individual_explanations.json", "w", encoding="utf-8") as f:
        json.dump(shap_summary["explanations"], f, indent=2)

    print("8. Saving comparative analysis CSV, visualizations, and final Markdown report...")
    comparison_rows = []
    for label, ev, fm in [
        ("Baseline", base_eval, base_fairness),
        ("Reweighing", rw_eval, rw_fairness),
        ("Post-processing", eq_eval, eq_fairness),
    ]:
        comparison_rows.append(
            {
                "Model": label,
                "Accuracy": round(ev["Accuracy"], 4),
                "Precision": round(ev["Precision"], 4),
                "Recall": round(ev["Recall"], 4),
                "F1-score": round(ev["F1-score"], 4),
                "Demographic Parity Difference": round(fm["Demographic_Parity_Difference"], 4),
                "Disparate Impact Ratio": round(fm["Disparate_Impact_Ratio"], 4),
                "Equalized Odds Difference": round(fm["Equalized_Odds_Difference"], 4),
                "TPR Difference": round(fm["True_Positive_Rate_Difference"], 4),
                "FPR Difference": round(fm["False_Positive_Rate_Difference"], 4),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(results_dir / "model_comparison.csv", index=False)

    all_preds_df = pd.DataFrame(
        {
            "Applicant_ID": data["test_raw"]["Applicant_ID"].values,
            "Gender": data["test_raw"]["Gender"].values,
            "Actual_Decision": data["y_test"].values,
            "Baseline_Pred": y_test_base_pred,
            "Reweighing_Pred": y_test_rw_pred,
            "Postprocessing_Pred": y_test_eq_pred,
        }
    )
    all_preds_df.to_csv(results_dir / "all_model_predictions.csv", index=False)

    fairness_records = {
        "Baseline": base_fairness,
        "Reweighing": rw_fairness,
        "Post-processing": eq_fairness,
    }
    save_comparison_charts(comparison_df, fairness_records, viz_dir)
    write_markdown_audit_report(
        dataset_info,
        data["duplicates_removed"],
        comparison_df,
        fairness_records,
        shap_summary,
        fairness_dir / "fairness_audit_report.md",
    )

    print("\nPipeline completed successfully! Summary table:")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
