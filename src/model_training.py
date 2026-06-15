"""Model training for no-show prediction."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from utils import TRAINED_MODEL_PATH, save_artifact

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def get_models():
    """Return dictionary of model name -> untrained estimator."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42, class_weight="balanced"
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=100,
            random_state=42,
            eval_metric="logloss",
        )
    else:
        print("XGBoost not available — skipping gracefully.")
    return models


def split_data(X, y, test_size=0.2, random_state=42):
    """80/20 stratified train-test split."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def select_best_model(results: dict) -> str:
    """
    Select best model by F1-score, then Recall (healthcare priority).
    """
    ranked = sorted(
        results.items(),
        key=lambda item: (item[1]["f1_score"], item[1]["recall"]),
        reverse=True,
    )
    return ranked[0][0]


def train_and_select(X, y):
    """
    Train all models, evaluate, return best model and all results.

    Returns (best_model, best_name, results, X_test, y_test).
    """
    from evaluation import evaluate_model

    X_train, X_test, y_train, y_test = split_data(X, y)
    models = get_models()
    results = {}
    trained = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, name=name, plot_cm=True)
        results[name] = metrics
        trained[name] = model

    best_name = select_best_model(results)
    best_model = trained[best_name]
    save_artifact(best_model, TRAINED_MODEL_PATH)
    print(f"\nBest model: {best_name} (F1={results[best_name]['f1_score']:.4f}, "
          f"Recall={results[best_name]['recall']:.4f})")
    print(f"Saved to {TRAINED_MODEL_PATH}")

    return best_model, best_name, results, X_test, y_test
