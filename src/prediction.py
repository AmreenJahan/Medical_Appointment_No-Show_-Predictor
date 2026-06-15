"""Risk prediction for medical appointment no-shows."""

import pandas as pd

from feature_engineering import FEATURE_COLUMNS, encode_categoricals
from utils import (
    ENCODERS_PATH,
    FEATURE_NAMES_PATH,
    TRAINED_MODEL_PATH,
    get_risk_level,
    load_artifact,
)


def _age_group_label(age: int) -> str:
    if age <= 12:
        return "child"
    if age <= 25:
        return "young"
    if age <= 59:
        return "adult"
    return "senior"


def build_input_row(
    age: int,
    gender: str,
    neighbourhood: str,
    scholarship: int,
    hypertension: int,
    diabetes: int,
    alcoholism: int,
    sms_received: int,
    appointment_lead_time: int,
    appointment_dow: int = 0,
    encoders: dict = None,
) -> pd.DataFrame:
    """Build a single-row feature DataFrame from user inputs."""
    encoders = encoders or load_artifact(ENCODERS_PATH)

    row = pd.DataFrame(
        [
            {
                "age": age,
                "gender": gender,
                "neighbourhood": neighbourhood,
                "scholarship": scholarship,
                "hypertension": hypertension,
                "diabetes": diabetes,
                "alcoholism": alcoholism,
                "sms_received": sms_received,
                "appointment_lead_time": appointment_lead_time,
                "appointment_dow": appointment_dow,
                "age_group": _age_group_label(age),
                "handicap": 0,
            }
        ]
    )

    row, _ = encode_categoricals(row, fit=False, encoders=encoders)
    feature_names = load_artifact(FEATURE_NAMES_PATH) or FEATURE_COLUMNS
    return row[feature_names]


def predict_no_show(
    age: int,
    gender: str,
    neighbourhood: str,
    scholarship: int,
    hypertension: int,
    diabetes: int,
    alcoholism: int,
    sms_received: int,
    appointment_lead_time: int,
    appointment_dow: int = 0,
    model=None,
    encoders=None,
) -> dict:
    """
    Predict no-show probability and risk level from patient/appointment details.

    Returns dict with keys: probability, prediction, risk_level, label.
    """
    model = model or load_artifact(TRAINED_MODEL_PATH)
    X = build_input_row(
        age=age,
        gender=gender,
        neighbourhood=neighbourhood,
        scholarship=scholarship,
        hypertension=hypertension,
        diabetes=diabetes,
        alcoholism=alcoholism,
        sms_received=sms_received,
        appointment_lead_time=appointment_lead_time,
        appointment_dow=appointment_dow,
        encoders=encoders,
    )

    proba = float(model.predict_proba(X)[0][1])
    prediction = int(model.predict(X)[0])
    risk = get_risk_level(proba)

    return {
        "probability": proba,
        "prediction": prediction,
        "label": "No-show" if prediction == 1 else "Show",
        "risk_level": risk,
    }
