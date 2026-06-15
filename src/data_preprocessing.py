"""Data loading and preprocessing for the no-show dataset."""

import pandas as pd

from utils import PROCESSED_DATA_PATH, RAW_DATA_PATH, ensure_dirs


COLUMN_RENAME = {
    "Hipertension": "hypertension",
    "Handcap": "handicap",
    "No-show": "no_show",
    "ScheduledDay": "scheduled_day",
    "AppointmentDay": "appointment_day",
    "PatientId": "patient_id",
    "AppointmentID": "appointment_id",
    "Gender": "gender",
    "Age": "age",
    "Neighbourhood": "neighbourhood",
    "Scholarship": "scholarship",
    "Diabetes": "diabetes",
    "Alcoholism": "alcoholism",
    "SMS_received": "sms_received",
}


def load_raw_data(path: str = None) -> pd.DataFrame:
    """Load the raw CSV dataset from local path."""
    path = path or RAW_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place raw_data.csv in the data/ folder."
        )
    return pd.read_csv(path)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to snake_case."""
    df = df.copy()
    df.columns = [COLUMN_RENAME.get(c, c.lower()) for c in df.columns]
    return df


def convert_target(df: pd.DataFrame) -> pd.DataFrame:
    """Convert no-show target: Yes=1 (no-show), No=0 (show)."""
    df = df.copy()
    df["no_show"] = df["no_show"].map({"Yes": 1, "No": 0})
    if df["no_show"].isnull().any():
        raise ValueError("Unexpected values in no_show column.")
    df["no_show"] = df["no_show"].astype(int)
    return df


def convert_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse scheduled and appointment date columns."""
    df = df.copy()
    df["scheduled_day"] = pd.to_datetime(df["scheduled_day"], utc=True)
    df["appointment_day"] = pd.to_datetime(df["appointment_day"], utc=True)
    return df


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure correct data types for numeric and binary columns."""
    df = df.copy()
    binary_cols = [
        "scholarship",
        "hypertension",
        "diabetes",
        "alcoholism",
        "handicap",
        "sms_received",
    ]
    for col in binary_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["gender"] = df["gender"].astype(str).str.strip()
    df["neighbourhood"] = df["neighbourhood"].astype(str).str.strip()
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing critical values."""
    df = df.copy()
    critical = ["age", "gender", "neighbourhood", "no_show"]
    before = len(df)
    df = df.dropna(subset=critical)
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} rows with missing critical values.")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows."""
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed:
        print(f"Removed {removed} duplicate rows.")
    return df


def preprocess_data(save: bool = True, path: str = None) -> pd.DataFrame:
    """
    Full preprocessing pipeline.

    Returns cleaned DataFrame and optionally saves to processed_data.csv.
    """
    ensure_dirs()
    df = load_raw_data(path)
    print(f"Loaded {len(df):,} rows from raw dataset.")

    df = standardize_columns(df)
    df = convert_dates(df)
    df = convert_target(df)
    df = fix_dtypes(df)
    df = handle_missing_values(df)
    df = remove_duplicates(df)

    print(f"Preprocessed dataset: {len(df):,} rows, {df.shape[1]} columns.")

    if save:
        df.to_csv(PROCESSED_DATA_PATH, index=False)
        print(f"Saved processed data to {PROCESSED_DATA_PATH}")

    return df


if __name__ == "__main__":
    preprocess_data()
