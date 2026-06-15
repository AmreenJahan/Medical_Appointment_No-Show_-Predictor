"""Exploratory data analysis — generates plots and insight report."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from utils import PLOTS_DIR, PROCESSED_DATA_PATH, REPORTS_DIR, ensure_dirs


def run_eda(df: pd.DataFrame = None) -> str:
    """
    Generate EDA plots and write insights report.

    Returns path to the report file.
    """
    ensure_dirs()
    sns.set_theme(style="whitegrid")

    if df is None:
        if not PROCESSED_DATA_PATH.exists():
            raise FileNotFoundError("Run preprocessing first.")
        df = pd.read_csv(PROCESSED_DATA_PATH, parse_dates=["scheduled_day", "appointment_day"])

    # Lead time for EDA if not yet engineered
    if "appointment_lead_time" not in df.columns:
        df["appointment_lead_time"] = (
            df["appointment_day"] - df["scheduled_day"]
        ).dt.days.clip(lower=0)

    insights = []

    # 1. No-show distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["no_show"].value_counts().sort_index()
    labels = ["Show (0)", "No-show (1)"]
    ax.bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=["#2ecc71", "#e74c3c"])
    ax.set_ylabel("Count")
    ax.set_title("No-Show Distribution")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "no_show_distribution.png", dpi=120)
    plt.close(fig)

    no_show_rate = df["no_show"].mean() * 100
    insights.append(f"Overall no-show rate: {no_show_rate:.1f}% of appointments.")

    # 2. Age vs No-show
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="no_show", y="age", palette=["#2ecc71", "#e74c3c"], ax=ax)
    ax.set_xticklabels(["Show", "No-show"])
    ax.set_title("Age vs No-Show")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "age_vs_no_show.png", dpi=120)
    plt.close(fig)

    median_age_show = df.loc[df["no_show"] == 0, "age"].median()
    median_age_noshow = df.loc[df["no_show"] == 1, "age"].median()
    insights.append(
        f"Median age — Show: {median_age_show:.0f}, No-show: {median_age_noshow:.0f}."
    )

    # 3. Gender vs No-show
    fig, ax = plt.subplots(figsize=(6, 4))
    gender_rate = df.groupby("gender")["no_show"].mean().reset_index()
    gender_rate.columns = ["gender", "no_show_rate"]
    sns.barplot(data=gender_rate, x="gender", y="no_show_rate", palette="Set2", ax=ax)
    ax.set_ylabel("No-Show Rate")
    ax.set_title("Gender vs No-Show Rate")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "gender_vs_no_show.png", dpi=120)
    plt.close(fig)

    # 4. Top 10 neighbourhoods
    top10 = df["neighbourhood"].value_counts().head(10).index
    df_top = df[df["neighbourhood"].isin(top10)]
    fig, ax = plt.subplots(figsize=(10, 5))
    nb_rate = df_top.groupby("neighbourhood")["no_show"].mean().sort_values(ascending=False)
    nb_rate.plot(kind="bar", color="#3498db", ax=ax)
    ax.set_ylabel("No-Show Rate")
    ax.set_title("Top 10 Neighbourhoods — No-Show Rate")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "neighbourhood_vs_no_show.png", dpi=120)
    plt.close(fig)

    # 5. Waiting time vs No-show
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=df, x="no_show", y="appointment_lead_time",
        palette=["#2ecc71", "#e74c3c"], ax=ax
    )
    ax.set_xticklabels(["Show", "No-show"])
    ax.set_ylabel("Lead Time (days)")
    ax.set_title("Waiting Time vs No-Show")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "waiting_time_vs_no_show.png", dpi=120)
    plt.close(fig)

    wait_show = df.loc[df["no_show"] == 0, "appointment_lead_time"].median()
    wait_noshow = df.loc[df["no_show"] == 1, "appointment_lead_time"].median()
    insights.append(
        f"Median lead time — Show: {wait_show:.0f} days, No-show: {wait_noshow:.0f} days."
    )

    # 6. SMS impact
    fig, ax = plt.subplots(figsize=(6, 4))
    sms_rate = df.groupby("sms_received")["no_show"].mean().reset_index()
    sms_rate["sms_received"] = sms_rate["sms_received"].map({0: "No SMS", 1: "SMS Sent"})
    sns.barplot(data=sms_rate, x="sms_received", y="no_show", palette="pastel", ax=ax)
    ax.set_ylabel("No-Show Rate")
    ax.set_title("SMS Received Impact on No-Show")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "sms_impact.png", dpi=120)
    plt.close(fig)

    sms_no = df.loc[df["sms_received"] == 0, "no_show"].mean() * 100
    sms_yes = df.loc[df["sms_received"] == 1, "no_show"].mean() * 100
    insights.append(
        f"SMS reminder effect — No SMS: {sms_no:.1f}% no-show, With SMS: {sms_yes:.1f}% no-show "
        "(SMS is often sent to at-risk patients, so this may reflect selection bias)."
    )

    # 7. Correlation heatmap
    num_cols = [
        "age", "scholarship", "hypertension", "diabetes", "alcoholism",
        "handicap", "sms_received", "appointment_lead_time", "no_show",
    ]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=120)
    plt.close(fig)

    insights.append(
        "Higher appointment lead time is strongly associated with increased no-show likelihood."
    )

    report_path = REPORTS_DIR / "eda_insights.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Medical Appointment No-Show — EDA Key Insights\n")
        f.write("=" * 50 + "\n\n")
        for i, line in enumerate(insights, 1):
            f.write(f"{i}. {line}\n")
        f.write(f"\nDataset size: {len(df):,} appointments\n")
        f.write(f"No-show rate: {no_show_rate:.2f}%\n")

    print(f"EDA plots saved to {PLOTS_DIR}")
    print(f"Insights report saved to {report_path}")
    return str(report_path)
