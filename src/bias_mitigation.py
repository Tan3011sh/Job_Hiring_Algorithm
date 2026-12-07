"""
Bias Mitigation Module Using IBM AI Fairness 360 (AIF360)
=========================================================

Implements two AIF360 bias mitigation algorithms:
1. Reweighing (Pre-processing):
   Assigns instance weights to training samples so that protected group and
   outcome combinations become statistically balanced before model training.
   Applied ONLY to the training set.
2. EqOddsPostprocessing (Post-processing):
   Learns randomized group-specific label adjustments on validation predictions
   and validation ground truth to equalize True Positive Rates and False Positive
   Rates across demographic groups. Never uses test labels during fitting.
"""

import pandas as pd
from aif360.algorithms.preprocessing.reweighing import Reweighing
from aif360.algorithms.postprocessing.eq_odds_postprocessing import EqOddsPostprocessing

from src.fairness_analysis import (
    PRIVILEGED_GROUPS,
    UNPRIVILEGED_GROUPS,
    build_aif360_dataset,
)
from src.model_training import train_logistic_regression


def apply_reweighing(X_train, y_train, prot_train, random_state=42):
    """
    Apply AIF360 Reweighing to the training dataset ONLY, extract sample weights,
    and train a Logistic Regression model using those sample weights.

    Returns
    -------
    dict with keys:
        - model: fitted LogisticRegression model
        - sample_weights: 1D numpy array of instance weights
        - weight_summary: DataFrame showing mean weight per (Gender, Hiring_Decision)
    """
    bld_train = build_aif360_dataset(X_train, y_train, prot_train)

    reweigher = Reweighing(
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS,
    )
    bld_train_reweighed = reweigher.fit_transform(bld_train)
    sample_weights = bld_train_reweighed.instance_weights.copy()

    # Train Logistic Regression on the same training features using sample weights
    reweighed_model = train_logistic_regression(
        X_train,
        y_train,
        sample_weight=sample_weights,
        random_state=random_state,
    )

    weight_df = pd.DataFrame(
        {
            "Gender": ["Male" if g == 1 else "Female" for g in prot_train],
            "Hiring_Decision": y_train.values,
            "Sample_Weight": sample_weights,
        }
    )
    weight_summary = (
        weight_df.groupby(["Gender", "Hiring_Decision"])["Sample_Weight"]
        .agg(["count", "mean"])
        .reset_index()
    )

    return {
        "model": reweighed_model,
        "sample_weights": sample_weights,
        "weight_summary": weight_summary,
    }


def apply_equalized_odds_postprocessing(
    bld_val_true,
    bld_val_pred,
    bld_test_pred,
    random_state=42,
):
    """
    Fit AIF360 EqOddsPostprocessing on validation ground truth and validation
    predictions ONLY (no test labels are used), then transform test predictions.

    Returns
    -------
    dict with keys:
        - postprocessor: fitted EqOddsPostprocessing object
        - bld_test_postprocessed: transformed AIF360 BinaryLabelDataset
        - y_test_postprocessed: 1D numpy int array of post-processed test labels
    """
    postprocessor = EqOddsPostprocessing(
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS,
        seed=random_state,
    )
    # Fit strictly on validation set true labels vs validation set predictions
    postprocessor.fit(bld_val_true, bld_val_pred)

    # Apply learned transformation to test predictions
    bld_test_postprocessed = postprocessor.predict(bld_test_pred)
    y_test_postprocessed = bld_test_postprocessed.labels.ravel().astype(int)

    return {
        "postprocessor": postprocessor,
        "bld_test_postprocessed": bld_test_postprocessed,
        "y_test_postprocessed": y_test_postprocessed,
    }

