import sqlite3
import pandas as pd


def load_ml_transactions(db_path="data/upi_sentinel.db"):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM ml_scored_transactions", conn)
    conn.close()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def detect_mule_accounts(df):
    """
    Finds accounts that act like a funnel:
    - Receive money (total_in > 0)
    - Quickly send out 70%+ of what they received (pass_through_ratio >= 0.70)
    """
    money_in = df.groupby("beneficiary_id")["amount"].sum().to_dict()
    money_out = df.groupby("user_id")["amount"].sum().to_dict()
    senders_per_acct = df.groupby("beneficiary_id")["user_id"].nunique().to_dict()

    mule_accounts = set()
    mule_summary = []

    for acct, total_in in money_in.items():
        total_out = money_out.get(acct, 0.0)
        if total_in <= 0 or total_out <= 0:
            continue

        pass_through_ratio = total_out / total_in
        unique_senders = senders_per_acct.get(acct, 0)

        # Flag as mule if it forwards >= 70% of received money and moves a large sum
        if pass_through_ratio >= 0.70 and total_in >= 20000:
            mule_accounts.add(acct)
            mule_summary.append({
                "account": acct,
                "unique_senders": unique_senders,
                "total_in": round(total_in, 2),
                "total_out": round(total_out, 2),
                "pass_through_pct": round(pass_through_ratio * 100, 1),
            })

    return mule_accounts, pd.DataFrame(mule_summary)


def compute_hybrid_scores(df, mule_accounts):
    final_scores = []
    final_levels = []
    mule_flags = []
    final_reasons = []

    for _, row in df.iterrows():
        rule_score = row["rule_risk_score"]
        ml_score = row["ml_risk_score"]
        reasons = row["rule_risk_reasons"]

        # Blend: 60% Rules + 40% Isolation Forest ML
        blended = (0.60 * rule_score) + (0.40 * ml_score)

        # Check if sender or receiver is a suspected mule account
        is_mule_tx = (
            row["user_id"] in mule_accounts
            or row["beneficiary_id"] in mule_accounts
        )

        if is_mule_tx:
            blended += 25
            mule_note = f"Suspected mule-account transfer ({row['user_id']} -> {row['beneficiary_id']})"
            reasons = f"{reasons}; {mule_note}" if reasons != "Normal behavior" else mule_note

        # Cap final score between 0 and 100
        score = round(min(blended, 100), 1)

        # Final risk tier
        if score >= 60:
            level = "HIGH"
        elif score >= 30:
            level = "MEDIUM"
        else:
            level = "LOW"

        final_scores.append(score)
        final_levels.append(level)
        mule_flags.append(1 if is_mule_tx else 0)
        final_reasons.append(reasons)

    df["is_mule_flag"] = mule_flags
    df["final_risk_score"] = final_scores
    df["final_risk_level"] = final_levels
    df["final_reasons"] = final_reasons
    return df


if __name__ == "__main__":
    df = load_ml_transactions()
    mule_accounts, mule_df = detect_mule_accounts(df)
    final_df = compute_hybrid_scores(df, mule_accounts)

    # Save final results to SQLite and CSV
    conn = sqlite3.connect("data/upi_sentinel.db")
    final_df.to_sql("final_scored_transactions", conn, if_exists="replace", index=False)
    conn.close()
    final_df.to_csv("data/final_scored_results.csv", index=False)

    print("Suspected Mule Accounts Detected:")
    if not mule_df.empty:
        print(mule_df.to_string(index=False), "\n")
    else:
        print("None detected.\n")

    print("Final Hybrid Risk Level Breakdown:")
    print(final_df["final_risk_level"].value_counts(), "\n")

    print("Confusion Check (Actual Fraud Label vs. Final Hybrid Risk Level):")
    print(pd.crosstab(final_df["is_fraud_label"], final_df["final_risk_level"]))