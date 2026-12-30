import sqlite3
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# The 6 numeric clues (features) the ML model will look at
FEATURES = [
    "amount",
    "hour",
    "is_new_device",
    "is_new_beneficiary",
    "is_location_change",
    "tx_last_60m",
]


def load_scored_transactions(db_path="data/upi_sentinel.db"):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM scored_transactions", conn)
    conn.close()
    return df


def run_isolation_forest(df):
    # 1. Pick only the 6 numeric columns
    X = df[FEATURES].fillna(0)

    # 2. Scale the numbers so "amount" (e.g. 50000) doesn't overpower "is_new_device" (0 or 1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Create and train the Isolation Forest model
    # contamination=0.11 means we roughly expect ~11% anomalies in this dataset
    model = IsolationForest(
        n_estimators=100,
        contamination=0.11,
        random_state=42,
    )
    preds = model.fit_predict(X_scaled)  # Returns: 1 (normal) or -1 (anomaly)

    # 4. Get raw anomaly scores (lower = more weird) and convert to 0–100 (higher = more weird)
    raw_scores = model.decision_function(X_scaled)
    min_s, max_s = raw_scores.min(), raw_scores.max()
    ml_risk_score = ((max_s - raw_scores) / (max_s - min_s) * 100).round(1)

    df["ml_is_anomaly"] = [1 if p == -1 else 0 for p in preds]
    df["ml_risk_score"] = ml_risk_score
    return df


if __name__ == "__main__":
    df = load_scored_transactions()
    ml_df = run_isolation_forest(df)

    # Save back to SQLite and CSV
    conn = sqlite3.connect("data/upi_sentinel.db")
    ml_df.to_sql("ml_scored_transactions", conn, if_exists="replace", index=False)
    conn.close()
    ml_df.to_csv("data/ml_scored_results.csv", index=False)

    print("Isolation Forest Anomaly Count:")
    print(ml_df["ml_is_anomaly"].value_counts().rename({0: "NORMAL", 1: "ANOMALY"}), "\n")

    print("Confusion Check (Actual Fraud Label vs. ML Anomaly Flag):")
    print(pd.crosstab(ml_df["is_fraud_label"], ml_df["ml_is_anomaly"]), "\n")

    print("Average ML Risk Score (0–100) by Actual Label:")
    print(ml_df.groupby("is_fraud_label")["ml_risk_score"].mean().round(1))