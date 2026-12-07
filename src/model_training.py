"""
Baseline Model Training and Evaluation Module
=============================================

Trains a simple, interpretable Logistic Regression classifier (without protected
attributes as input features) and evaluates predictive performance using standard
classification metrics.
"""

import json
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def train_logistic_regression(X_train, y_train, sample_weight=None, random_state=42):
    """
    Train a Logistic Regression binary classifier.

    Parameters
    ----------
    X_train : pd.DataFrame or np.ndarray
        Scaled training features (excluding protected attributes).
    y_train : pd.Series or np.ndarray
        Binary target labels (0 = Rejected, 1 = Selected).
    sample_weight : np.ndarray, optional
        Sample weights (used during Reweighing bias mitigation).
    random_state : int
        Random seed for reproducibility.
    """
    model = LogisticRegression(random_state=random_state, max_iter=1000)
    if sample_weight is not None:
        model.fit(X_train, y_train, sample_weight=sample_weight)
    else:
        model.fit(X_train, y_train)
    return model


def predict_with_model(model, X):
    """Return predicted binary labels and positive-class probabilities."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return y_pred, y_prob


def evaluate_predictions(y_true, y_pred):
    """
    Compute standard classification performance metrics:
    Accuracy, Precision, Recall, F1-score, Confusion Matrix, and Classification Report.
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    report_str = classification_report(
        y_true,
        y_pred,
        target_names=["Rejected (0)", "Selected (1)"],
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=["Rejected (0)", "Selected (1)"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-score": f1,
        "Confusion_Matrix": cm.tolist(),
        "Classification_Report_Text": report_str,
        "Classification_Report_Dict": report_dict,
    }


def save_baseline_outputs(
    test_raw,
    y_test,
    y_pred,
    y_prob,
    eval_results,
    results_dir,
):
    """Save baseline test predictions and evaluation summary to outputs/results/."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.DataFrame(
        {
            "Applicant_ID": test_raw["Applicant_ID"].values,
            "Gender": test_raw["Gender"].values,
            "Actual_Decision": y_test.values,
            "Baseline_Prediction": y_pred,
            "Baseline_Probability": y_prob.round(4),
        }
    )
    pred_df.to_csv(results_dir / "baseline_predictions.csv", index=False)

    summary = {
        "Accuracy": round(eval_results["Accuracy"], 4),
        "Precision": round(eval_results["Precision"], 4),
        "Recall": round(eval_results["Recall"], 4),
        "F1-score": round(eval_results["F1-score"], 4),
        "Confusion_Matrix": eval_results["Confusion_Matrix"],
    }
    with open(results_dir / "baseline_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(results_dir / "baseline_classification_report.txt", "w", encoding="utf-8") as f:
        f.write("Baseline Logistic Regression Evaluation\n")
        f.write("=" * 42 + "\n")
        f.write(f"Accuracy : {eval_results['Accuracy']:.4f}\n")
        f.write(f"Precision: {eval_results['Precision']:.4f}\n")
        f.write(f"Recall   : {eval_results['Recall']:.4f}\n")
        f.write(f"F1-score : {eval_results['F1-score']:.4f}\n\n")
        f.write("Confusion Matrix (rows=Actual [0,1], cols=Predicted [0,1]):\n")
        f.write(str(eval_results["Confusion_Matrix"]) + "\n\n")
        f.write("Classification Report:\n")
        f.write(eval_results["Classification_Report_Text"])

