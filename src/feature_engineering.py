"""Feature engineering for no-show prediction."""

import pandas as pd
from sklearn.preprocessing import LabelEncoder

from utils import ENCODERS_PATH, FEATURE_NAMES_PATH, NEIGHBOURHOODS_PATH, save_artifact


def create_lead_time(df: pd.DataFrame) -> pd.DataFrame:
    """Appointment lead time in days (scheduled to appointment)."""
    df = df.copy()
    df["appointment_lead_time"] = (
        df["appointment_day"] - df["scheduled_day"]
    ).dt.days.clip(lower=0)
    return df


def create_day_of_week(df: pd.DataFrame) -> pd.DataFrame:
    """Day of week from appointment date (0=Monday)."""
    df = df.copy()
    df["appointment_dow"] = df["appointment_day"].dt.dayofweek
    return df


def create_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Bin age into meaningful groups."""
    df = df.copy()
    bins = [-1, 12, 25, 59, 150]
    labels = ["child", "young", "adult", "senior"]
    df["age_group"] = pd.cut(df["age"], bins=bins, labels=labels)
    return df


def encode_categoricals(df: pd.DataFrame, fit: bool = True, encoders: dict = None):
    """
    Label-encode gender, neighbourhood, sms_received, and age_group.

    Returns (encoded_df, encoders_dict).
    """
    df = df.copy()
    encoders = encoders or {}
    cat_cols = ["gender", "neighbourhood", "sms_received", "age_group"]

    for col in cat_cols:
        if fit:
            le = LabelEncoder()
            df[f"{col}_encoded"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            # Handle unseen categories at inference time
            known = set(le.classes_)
            df[col] = df[col].astype(str).apply(
                lambda x: x if x in known else le.classes_[0]
            )
            df[f"{col}_encoded"] = le.transform(df[col])

    return df, encoders


def drop_unnecessary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove IDs and raw date columns not used for modeling."""
    drop_cols = [
        "patient_id",
        "appointment_id",
        "scheduled_day",
        "appointment_day",
        "gender",
        "neighbourhood",
        "age_group",
        "sms_received",
    ]
    existing = [c for c in drop_cols if c in df.columns]
    return df.drop(columns=existing)


FEATURE_COLUMNS = [
    "age",
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "handicap",
    "appointment_lead_time",
    "appointment_dow",
    "gender_encoded",
    "neighbourhood_encoded",
    "sms_received_encoded",
    "age_group_encoded",
]


def engineer_features(df: pd.DataFrame, fit: bool = True, encoders: dict = None):
    """
    Full feature engineering pipeline.

    Returns (X, y, encoders, feature_names).
    """
    df = create_lead_time(df)
    df = create_day_of_week(df)
    df = create_age_group(df)
    df, encoders = encode_categoricals(df, fit=fit, encoders=encoders)

    y = df["no_show"]
    df = drop_unnecessary_columns(df)

    X = df[FEATURE_COLUMNS].copy()

    if fit:
        neighbourhoods = sorted(
            encoders["neighbourhood"].classes_.tolist()
        )
        save_artifact(encoders, ENCODERS_PATH)
        save_artifact(FEATURE_COLUMNS, FEATURE_NAMES_PATH)
        save_artifact(neighbourhoods, NEIGHBOURHOODS_PATH)

    return X, y, encoders, FEATURE_COLUMNS
