"""
Data Generation and Preprocessing Module
========================================

This module handles:
1. Generating a reproducible, realistic SYNTHETIC hiring dataset when no
   publicly available real-world hiring dataset with protected demographic
   attributes and hiring outcomes is available.
2. Loading and inspecting the dataset (shape, columns, data types, missing values).
3. Removing duplicate records and splitting into Train / Validation / Test sets
   before fitting imputers or scalers (to prevent data leakage).
4. Encoding categorical variables and scaling numerical features.
5. Keeping the protected attribute (`Gender`) separated for AIF360 fairness
   auditing while excluding it from model input features.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


EDUCATION_MAPPING = {
    "High School": 0,
    "Bachelor's": 1,
    "Master's": 2,
    "PhD": 3,
}

GENDER_MAPPING = {
    "Female": 0,
    "Male": 1,
}

FEATURE_COLUMNS = [
    "Age",
    "Education_Level_Encoded",
    "Years_of_Experience",
    "Technical_Skills_Score",
    "Communication_Score",
    "Interview_Score",
    "Previous_Experience",
]


def generate_synthetic_hiring_dataset(
    output_path,
    n_samples=2500,
    random_state=42,
):
    """
    Generate a realistic SYNTHETIC hiring dataset with controlled demographic
    disparities for educational bias-auditing and mitigation experiments.

    Note: This dataset is 100% synthetic and is NOT real-world hiring data.
    """
    rng = np.random.default_rng(random_state)

    applicant_ids = [f"APP_{i:04d}" for i in range(1, n_samples + 1)]
    genders = rng.choice(["Male", "Female"], size=n_samples, p=[0.52, 0.48])
    is_male = (genders == "Male").astype(int)

    ages = np.clip(rng.normal(loc=33.0, scale=7.2, size=n_samples).round(), 21, 58).astype(int)

    education_levels = rng.choice(
        ["High School", "Bachelor's", "Master's", "PhD"],
        size=n_samples,
        p=[0.12, 0.50, 0.28, 0.10],
    )
    edu_numeric = np.array([EDUCATION_MAPPING[e] for e in education_levels])

    # Experience grows naturally with age, independent of gender
    years_exp = np.clip(
        (ages - 21) * rng.uniform(0.45, 0.72, size=n_samples)
        + rng.normal(0.0, 1.3, size=n_samples),
        0.0,
        25.0,
    ).round(1)

    # Objective skill scores: equal distributions across genders
    tech_scores = np.clip(
        64.0
        + 3.0 * edu_numeric
        + 0.7 * years_exp
        + rng.normal(0.0, 10.5, size=n_samples),
        25.0,
        100.0,
    ).round(1)

    comm_scores = np.clip(
        66.0
        + 2.0 * edu_numeric
        + 0.35 * years_exp
        + rng.normal(0.0, 10.0, size=n_samples),
        30.0,
        100.0,
    ).round(1)

    # Previous relevant industry experience: correlated with years_exp plus mild historical access gap
    prev_exp_logit = -1.2 + 0.38 * years_exp + 0.55 * is_male + rng.normal(0.0, 0.6, size=n_samples)
    prev_exp_prob = 1.0 / (1.0 + np.exp(-prev_exp_logit))
    previous_experience = rng.binomial(1, prev_exp_prob)

    # Subjective interview score: reflects skills + communication, PLUS a realistic
    # historical interviewer bias against Female applicants (proxy bias)
    interview_scores = np.clip(
        0.42 * tech_scores
        + 0.38 * comm_scores
        + 0.9 * np.minimum(years_exp, 12.0)
        + 10.5 * is_male
        - 5.0
        + rng.normal(0.0, 5.0, size=n_samples),
        20.0,
        100.0,
    ).round(1)

    # Historical hiring outcome: driven by qualifications and interview score, plus
    # an unmeasured historical gender penalty in past selection decisions
    hiring_logit = (
        -15.4
        + 0.068 * tech_scores
        + 0.042 * comm_scores
        + 0.075 * interview_scores
        + 0.090 * years_exp
        + 0.35 * edu_numeric
        + 0.40 * previous_experience
        + 1.05 * is_male
        + rng.normal(0.0, 0.45, size=n_samples)
    )
    hiring_prob = 1.0 / (1.0 + np.exp(-hiring_logit))
    hiring_decision = rng.binomial(1, hiring_prob)

    df = pd.DataFrame(
        {
            "Applicant_ID": applicant_ids,
            "Age": ages,
            "Gender": genders,
            "Education_Level": education_levels,
            "Years_of_Experience": years_exp,
            "Technical_Skills_Score": tech_scores,
            "Communication_Score": comm_scores,
            "Interview_Score": interview_scores,
            "Previous_Experience": previous_experience,
            "Hiring_Decision": hiring_decision,
        }
    )

    # Inject small, realistic missing values (~1.5% in selected columns) so cleaning is demonstrated
    missing_idx_comm = rng.choice(n_samples, size=25, replace=False)
    missing_idx_exp = rng.choice(n_samples, size=20, replace=False)
    missing_idx_edu = rng.choice(n_samples, size=15, replace=False)
    df.loc[missing_idx_comm, "Communication_Score"] = np.nan
    df.loc[missing_idx_exp, "Years_of_Experience"] = np.nan
    df.loc[missing_idx_edu, "Education_Level"] = np.nan

    # Append 12 duplicate records so duplicate removal is genuinely exercised
    duplicate_rows = df.sample(n=12, random_state=random_state)
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def load_dataset(csv_path):
    """Load the hiring dataset from CSV using Pandas."""
    return pd.read_csv(csv_path)


def inspect_dataset(df):
    """Return a structured summary of dataset shape, columns, dtypes, missing values, and duplicates."""
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_count": int(df.duplicated().sum()),
        "target_distribution": df["Hiring_Decision"].value_counts().to_dict(),
        "gender_distribution": df["Gender"].value_counts().to_dict(),
    }


def preprocess_and_split(
    raw_df,
    processed_dir,
    random_state=42,
):
    """
    Clean duplicates, split into Train (60%), Validation (20%), and Test (20%),
    impute missing values using Train statistics only, encode categoricals,
    scale numerical features using Train statistics only, and keep Gender
    separated as the protected attribute.

    Returns a dictionary containing all splits, feature names, scaler, and summary stats.
    """
    df = raw_df.copy()

    # 1. Remove duplicate records
    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = rows_before - len(df)

    # 2. Ensure target and protected attribute have no missing entries
    df = df.dropna(subset=["Gender", "Hiring_Decision"]).reset_index(drop=True)

    # 3. Map protected attribute (`Female`=0 unprivileged, `Male`=1 privileged)
    df["Gender_Protected"] = df["Gender"].map(GENDER_MAPPING).astype(int)

    # Create combined stratification key so target and gender proportions match across splits
    stratify_key = df["Hiring_Decision"].astype(str) + "_" + df["Gender_Protected"].astype(str)

    # 4. Split into Train (60%) and Temp (40%), then Temp into Val (20%) and Test (20%)
    train_df, temp_df = train_test_split(
        df,
        test_size=0.40,
        random_state=random_state,
        stratify=stratify_key,
    )

    temp_stratify = temp_df["Hiring_Decision"].astype(str) + "_" + temp_df["Gender_Protected"].astype(str)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=random_state,
        stratify=temp_stratify,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # 5. Impute missing values using ONLY training set statistics (no data leakage)
    numeric_impute_cols = [
        "Age",
        "Years_of_Experience",
        "Technical_Skills_Score",
        "Communication_Score",
        "Interview_Score",
        "Previous_Experience",
    ]
    train_medians = train_df[numeric_impute_cols].median()
    train_edu_mode = train_df["Education_Level"].mode()[0]

    for split_df in (train_df, val_df, test_df):
        for col in numeric_impute_cols:
            split_df[col] = split_df[col].fillna(train_medians[col])
        split_df["Education_Level"] = split_df["Education_Level"].fillna(train_edu_mode)
        split_df["Education_Level_Encoded"] = (
            split_df["Education_Level"].map(EDUCATION_MAPPING).astype(int)
        )

    # 6. Keep unscaled feature copies (useful for readable SHAP individual explanations)
    X_train_unscaled = train_df[FEATURE_COLUMNS].copy()
    X_val_unscaled = val_df[FEATURE_COLUMNS].copy()
    X_test_unscaled = test_df[FEATURE_COLUMNS].copy()

    # 7. Scale features using StandardScaler fitted ONLY on training data
    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train_unscaled),
        columns=FEATURE_COLUMNS,
    )
    X_val = pd.DataFrame(
        scaler.transform(X_val_unscaled),
        columns=FEATURE_COLUMNS,
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test_unscaled),
        columns=FEATURE_COLUMNS,
    )

    y_train = train_df["Hiring_Decision"].astype(int).reset_index(drop=True)
    y_val = val_df["Hiring_Decision"].astype(int).reset_index(drop=True)
    y_test = test_df["Hiring_Decision"].astype(int).reset_index(drop=True)

    prot_train = train_df["Gender_Protected"].astype(int).reset_index(drop=True)
    prot_val = val_df["Gender_Protected"].astype(int).reset_index(drop=True)
    prot_test = test_df["Gender_Protected"].astype(int).reset_index(drop=True)

    # 8. Save processed datasets to data/processed/
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    for split_name, X_split, y_split, prot_split, raw_split in [
        ("train", X_train, y_train, prot_train, train_df),
        ("val", X_val, y_val, prot_val, val_df),
        ("test", X_test, y_test, prot_test, test_df),
    ]:
        out_df = X_split.copy()
        out_df["Applicant_ID"] = raw_split["Applicant_ID"].values
        out_df["Gender_Protected"] = prot_split.values
        out_df["Hiring_Decision"] = y_split.values
        out_df.to_csv(processed_dir / f"{split_name}_processed.csv", index=False)

    # Save unscaled test reference for readable individual SHAP explanations
    test_unscaled_ref = X_test_unscaled.copy()
    test_unscaled_ref["Applicant_ID"] = test_df["Applicant_ID"].values
    test_unscaled_ref["Gender"] = test_df["Gender"].values
    test_unscaled_ref["Education_Level"] = test_df["Education_Level"].values
    test_unscaled_ref["Hiring_Decision"] = y_test.values
    test_unscaled_ref.to_csv(processed_dir / "test_unscaled.csv", index=False)

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "X_train_unscaled": X_train_unscaled,
        "X_val_unscaled": X_val_unscaled,
        "X_test_unscaled": X_test_unscaled,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "prot_train": prot_train,
        "prot_val": prot_val,
        "prot_test": prot_test,
        "train_raw": train_df,
        "val_raw": val_df,
        "test_raw": test_df,
        "feature_names": FEATURE_COLUMNS,
        "scaler": scaler,
        "duplicates_removed": duplicates_removed,
    }
