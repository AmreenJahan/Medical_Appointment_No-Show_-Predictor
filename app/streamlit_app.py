"""Streamlit web app for real-time no-show prediction."""

import sys
from pathlib import Path

import streamlit as st

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from prediction import predict_no_show
from utils import NEIGHBOURHOODS_PATH, TRAINED_MODEL_PATH, load_artifact

st.set_page_config(
    page_title="No-Show Predictor",
    page_icon="🏥",
    layout="wide",
)


@st.cache_resource
def load_model_and_neighbourhoods():
    """Load trained model and neighbourhood list once."""
    if not TRAINED_MODEL_PATH.exists():
        st.error(
            "Trained model not found. Run `python main.py` first to train the model."
        )
        st.stop()
    model = load_artifact(TRAINED_MODEL_PATH)
    neighbourhoods = load_artifact(NEIGHBOURHOODS_PATH)
    return model, neighbourhoods


def main():
    st.title("Medical Appointment No-Show Predictor")
    st.markdown(
        "Predict whether a patient is likely to miss their medical appointment "
        "based on demographic, medical, and scheduling details."
    )

    model, neighbourhoods = load_model_and_neighbourhoods()

    with st.sidebar:
        st.header("Patient & Appointment Details")

        age = st.number_input("Age", min_value=0, max_value=120, value=35, step=1)
        gender = st.selectbox("Gender", options=["F", "M"])
        neighbourhood = st.selectbox("Neighbourhood", options=neighbourhoods)
        scholarship = st.selectbox("Scholarship", options=[0, 1], format_func=lambda x: "Yes" if x else "No")
        hypertension = st.selectbox("Hypertension", options=[0, 1], format_func=lambda x: "Yes" if x else "No")
        diabetes = st.selectbox("Diabetes", options=[0, 1], format_func=lambda x: "Yes" if x else "No")
        alcoholism = st.selectbox("Alcoholism", options=[0, 1], format_func=lambda x: "Yes" if x else "No")
        sms_received = st.selectbox("SMS Received", options=[0, 1], format_func=lambda x: "Yes" if x else "No")
        appointment_lead_time = st.number_input(
            "Appointment Lead Time (days)", min_value=0, max_value=365, value=7, step=1
        )

        predict_btn = st.button("Predict", type="primary", use_container_width=True)

    # Main panel
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input Summary")
        st.write(f"**Age:** {age}")
        st.write(f"**Gender:** {'Female' if gender == 'F' else 'Male'}")
        st.write(f"**Neighbourhood:** {neighbourhood}")
        st.write(f"**Lead Time:** {appointment_lead_time} days")
        st.write(f"**SMS Reminder:** {'Yes' if sms_received else 'No'}")

    with col2:
        st.subheader("Prediction Results")

        if predict_btn:
            try:
                result = predict_no_show(
                    age=age,
                    gender=gender,
                    neighbourhood=neighbourhood,
                    scholarship=scholarship,
                    hypertension=hypertension,
                    diabetes=diabetes,
                    alcoholism=alcoholism,
                    sms_received=sms_received,
                    appointment_lead_time=appointment_lead_time,
                    model=model,
                )

                prob_pct = result["probability"] * 100
                risk = result["risk_level"]
                label = result["label"]

                risk_colors = {"Low": "green", "Medium": "orange", "High": "red"}
                color = risk_colors.get(risk, "gray")

                st.metric("Prediction", label)
                st.metric("No-Show Probability", f"{prob_pct:.1f}%")
                st.markdown(
                    f"**Risk Category:** :{color}[**{risk}**]"
                )

                st.progress(min(prob_pct / 100, 1.0))

                if risk == "High":
                    st.warning(
                        "High risk of no-show. Consider sending an SMS reminder "
                        "or scheduling a confirmation call."
                    )
                elif risk == "Medium":
                    st.info("Moderate no-show risk. A reminder may help improve attendance.")
                else:
                    st.success("Low no-show risk. Patient is likely to attend.")

            except Exception as e:
                st.error(f"Prediction failed: {e}")
        else:
            st.info('Fill in the details and click **Predict** to see results.')


if __name__ == "__main__":
    main()
