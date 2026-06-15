"""
Main pipeline: preprocessing → EDA → feature engineering → training → evaluation.
"""

import sys
from pathlib import Path

# Allow imports from src/
SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

from data_preprocessing import preprocess_data
from eda import run_eda
from evaluation import plot_feature_importance, print_comparison_table
from feature_engineering import engineer_features
from model_training import train_and_select
from utils import ensure_dirs


def main():
    print("=" * 60)
    print("Medical Appointment No-Show Predictor — Pipeline")
    print("=" * 60)

    ensure_dirs()

    # Step 1: Preprocessing
    print("\n[1/4] Data Preprocessing...")
    df = preprocess_data(save=True)

    # Step 2: EDA
    print("\n[2/4] Exploratory Data Analysis...")
    run_eda(df)

    # Step 3: Feature Engineering
    print("\n[3/4] Feature Engineering...")
    X, y, encoders, feature_names = engineer_features(df, fit=True)
    print(f"Feature matrix: {X.shape[0]:,} samples × {X.shape[1]} features")

    # Step 4: Model Training & Evaluation
    print("\n[4/4] Model Training & Evaluation...")
    best_model, best_name, results, X_test, y_test = train_and_select(X, y)
    print_comparison_table(results)

    # Feature importance
    print("\nFeature Importance (best model)...")
    plot_feature_importance(best_model, feature_names)

    print("\n" + "=" * 60)
    print("Pipeline completed successfully!")
    print(f"Best model: {best_name}")
    print("Run the app: streamlit run app/streamlit_app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
