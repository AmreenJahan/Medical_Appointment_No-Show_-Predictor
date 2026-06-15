"""Model evaluation metrics and visualizations."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from utils import PLOTS_DIR, ensure_dirs


def compute_metrics(y_true, y_pred):
    """Return dict of classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }


def plot_confusion_matrix(y_true, y_pred, name: str):
    """Save confusion matrix heatmap."""
    ensure_dirs()
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Show (0)", "No-show (1)"],
        yticklabels=["Show (0)", "No-show (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_")
    path = PLOTS_DIR / f"confusion_matrix_{safe_name}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def evaluate_model(model, X_test, y_test, name: str = "Model", plot_cm: bool = True):
    """Evaluate a fitted model and optionally plot confusion matrix."""
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    metrics["name"] = name

    print(f"\n--- {name} ---")
    for k in ["accuracy", "precision", "recall", "f1_score"]:
        print(f"  {k.replace('_', ' ').title()}: {metrics[k]:.4f}")

    if plot_cm:
        plot_confusion_matrix(y_test, y_pred, name)

    return metrics


def plot_feature_importance(model, feature_names, top_n=15):
    """Plot and save feature importance from tree-based or linear models."""
    ensure_dirs()
    importances = None

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])

    if importances is None:
        print("Model does not support feature importance extraction.")
        return None

    idx = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in idx]
    top_values = importances[idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=top_values, y=top_features, palette="viridis", ax=ax)
    ax.set_xlabel("Importance")
    ax.set_title("Top Features Influencing No-Show Prediction")
    plt.tight_layout()
    path = PLOTS_DIR / "feature_importance.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Feature importance plot saved to {path}")
    return path


def print_comparison_table(results: dict):
    """Print a summary table of all model metrics."""
    print("\n" + "=" * 70)
    print(f"{'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 70)
    for name, m in results.items():
        print(
            f"{name:<22} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
            f"{m['recall']:>10.4f} {m['f1_score']:>10.4f}"
        )
    print("=" * 70)
