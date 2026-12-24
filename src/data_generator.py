import random
import sqlite3
from datetime import datetime, timedelta
import pandas as pd

random.seed(42)

USERS = [f"USER_{i:03d}" for i in range(1, 51)]
NORMAL_MERCHANTS = [f"MERCH_{i:03d}" for i in range(1, 41)]
CITIES = ["Pune", "Mumbai", "Bengaluru", "Delhi", "Hyderabad"]
MULE_ACCOUNTS = ["MULE_A", "MULE_B", "MULE_C"]

# Give each user a "home" city, primary device, and typical spend range
USER_PROFILES = {
    u: {
        "home_city": random.choice(CITIES),
        "device_id": f"DEV_{u}",
        "avg_amount": random.randint(250, 1800),
    }
    for u in USERS
}

def generate_transactions(n_normal=440, n_fraud=50):
    rows = []
    start_time = datetime(2026, 12, 1, 8, 0, 0)
    tx_counter = 1

    # 1. Normal transactions
    for _ in range(n_normal):
        user = random.choice(USERS)
        prof = USER_PROFILES[user]
        ts = start_time + timedelta(
            days=random.randint(0, 20),
            hours=random.randint(8, 22),
            minutes=random.randint(0, 59),
        )
        amount = round(random.uniform(prof["avg_amount"] * 0.3, prof["avg_amount"] * 1.8), 2)
        rows.append({
            "transaction_id": f"TXN{tx_counter:04d}",
            "user_id": user,
            "beneficiary_id": random.choice(NORMAL_MERCHANTS),
            "amount": amount,
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "hour": ts.hour,
            "device_id": prof["device_id"],
            "is_new_device": 0,
            "is_new_beneficiary": random.choice([0, 0, 0, 1]),
            "city": prof["home_city"],
            "is_location_change": 0,
            "is_fraud_label": 0,
            "pattern_type": "normal",
        })
        tx_counter += 1

    # 2. Suspicious / Fraudulent transactions (Account Takeover + High Value + Late Night)
    for _ in range(n_fraud):
        user = random.choice(USERS)
        prof = USER_PROFILES[user]
        ts = start_time + timedelta(
            days=random.randint(0, 20),
            hours=random.choice([0, 1, 2, 3, 4, 23]),
            minutes=random.randint(0, 59),
        )
        amount = round(random.uniform(15000, 85000), 2)
        other_city = random.choice([c for c in CITIES if c != prof["home_city"]])
        rows.append({
            "transaction_id": f"TXN{tx_counter:04d}",
            "user_id": user,
            "beneficiary_id": f"UNKNOWN_{random.randint(100, 999)}",
            "amount": amount,
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "hour": ts.hour,
            "device_id": f"NEW_DEV_{tx_counter}",
            "is_new_device": 1,
            "is_new_beneficiary": 1,
            "city": other_city,
            "is_location_change": 1,
            "is_fraud_label": 1,
            "pattern_type": "account_takeover",
        })
        tx_counter += 1

    # 3. Mule-account ring (rapid pass-through: Victim -> MULE_A -> MULE_B -> MULE_C)
    base_ts = start_time + timedelta(days=15, hours=2, minutes=10)
    mule_hops = [
        ("USER_001", "MULE_A", 48000.0, 0),
        ("USER_005", "MULE_A", 32000.0, 2),
        ("MULE_A", "MULE_B", 78500.0, 5),
        ("MULE_B", "MULE_C", 77000.0, 8),
        ("USER_012", "MULE_B", 25000.0, 9),
        ("MULE_C", "CASHOUT_99", 99000.0, 12),
    ]
    for sender, receiver, amt, offset_min in mule_hops:
        ts = base_ts + timedelta(minutes=offset_min)
        rows.append({
            "transaction_id": f"TXN{tx_counter:04d}",
            "user_id": sender,
            "beneficiary_id": receiver,
            "amount": amt,
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "hour": ts.hour,
            "device_id": f"MULE_DEV_{sender}",
            "is_new_device": 1,
            "is_new_beneficiary": 1,
            "city": "Mumbai",
            "is_location_change": 1,
            "is_fraud_label": 1,
            "pattern_type": "mule_ring",
        })
        tx_counter += 1

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df

if __name__ == "__main__":
    df = generate_transactions()

    # Save to CSV
    df.to_csv("data/transactions_500.csv", index=False)

    # Save to SQLite
    conn = sqlite3.connect("data/upi_sentinel.db")
    df.to_sql("transactions", conn, if_exists="replace", index=False)
    conn.close()

    print(f"Saved {len(df)} transactions to CSV and SQLite (data/upi_sentinel.db)\n")
    print("Normal vs. Suspicious Pattern Comparison:")
    summary = df.groupby("is_fraud_label").agg(
        count=("transaction_id", "count"),
        avg_amount=("amount", "mean"),
        new_device_rate=("is_new_device", "mean"),
        new_beneficiary_rate=("is_new_beneficiary", "mean"),
        location_change_rate=("is_location_change", "mean"),
    ).round(2)
    print(summary)