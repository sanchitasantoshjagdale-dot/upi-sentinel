import sqlite3
import pandas as pd


def load_transactions(db_path="data/upi_sentinel.db"):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM transactions", conn)
    conn.close()
    # Convert text timestamp into real datetime objects so we can do time math
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def score_transactions(df):
    # Pre-calculate each user's average spending (behavioral baseline)
    user_avg_map = df.groupby("user_id")["amount"].mean().to_dict()

    risk_scores = []
    risk_levels = []
    risk_reasons = []
    tx_last_60m_list = []

    # Keep a memory of recent timestamps per user for velocity checks
    user_history = {}

    for _, row in df.iterrows():
        user = row["user_id"]
        ts = row["timestamp"]
        amount = row["amount"]

        score = 0
        reasons = []

        # --- Rule 1: Velocity Check (transactions by same user in last 60 min) ---
        past_times = user_history.get(user, [])
        recent_times = [t for t in past_times if (ts - t).total_seconds() <= 3600]
        tx_last_60m = len(recent_times)
        if tx_last_60m >= 2:
            score += 25
            reasons.append(f"High velocity ({tx_last_60m + 1} txns in 60 min)")

        # Update history with current transaction
        recent_times.append(ts)
        user_history[user] = recent_times
        tx_last_60m_list.append(tx_last_60m)

        # --- Rule 2: Amount vs. User's Average Spend ---
        user_avg = user_avg_map.get(user, 1000)
        if amount > 5 * user_avg and amount > 10000:
            score += 35
            reasons.append(f"Amount ₹{amount:,.0f} is >5x user avg (₹{user_avg:,.0f})")
        elif amount > 15000:
            score += 20
            reasons.append(f"High transaction amount (₹{amount:,.0f})")

        # --- Rule 3: New Device ---
        if row["is_new_device"] == 1:
            score += 25
            reasons.append("New/unrecognized device")

        # --- Rule 4: New Beneficiary ---
        if row["is_new_beneficiary"] == 1:
            score += 15
            reasons.append("First-time beneficiary")

        # --- Rule 5: Unusual Hour (11 PM to 4 AM) ---
        if row["hour"] in [23, 0, 1, 2, 3, 4]:
            score += 15
            reasons.append(f"Late-night transaction ({row['hour']}:00 hrs)")

        # --- Rule 6: Location Change ---
        if row["is_location_change"] == 1:
            score += 15
            reasons.append(f"Unusual location ({row['city']})")

        # Cap score at 100
        score = min(score, 100)

        # Classify into Low / Medium / High
        if score >= 65:
            level = "HIGH"
        elif score >= 35:
            level = "MEDIUM"
        else:
            level = "LOW"

        risk_scores.append(score)
        risk_levels.append(level)
        risk_reasons.append("; ".join(reasons) if reasons else "Normal behavior")

    df["tx_last_60m"] = tx_last_60m_list
    df["rule_risk_score"] = risk_scores
    df["rule_risk_level"] = risk_levels
    df["rule_risk_reasons"] = risk_reasons
    return df


if __name__ == "__main__":
    df = load_transactions()
    scored_df = score_transactions(df)

    # Save back to SQLite and CSV
    conn = sqlite3.connect("data/upi_sentinel.db")
    scored_df.to_sql("scored_transactions", conn, if_exists="replace", index=False)
    conn.close()
    scored_df.to_csv("data/rule_scored_results.csv", index=False)

    print("Risk Level Breakdown:")
    print(scored_df["rule_risk_level"].value_counts(), "\n")

    print("Confusion Check (Actual Fraud Label vs. Rule Risk Level):")
    print(pd.crosstab(scored_df["is_fraud_label"], scored_df["rule_risk_level"]), "\n")

    print("Sample HIGH Risk Alerts:")
    high = scored_df[scored_df["rule_risk_level"] == "HIGH"][
        ["transaction_id", "user_id", "amount", "rule_risk_score", "rule_risk_reasons"]
    ].head(5)
    print(high.to_string(index=False))