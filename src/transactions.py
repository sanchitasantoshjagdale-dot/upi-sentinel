import pandas as pd
data = pd.read_csv("data/transactions.csv")
print("UPI Transactions Data: ")

total = len(data)

print("Total Transactions:", total)

total_amt = data['amount'].sum()
print("Total Amount:", total_amt)

fraud_count = data['fraud'].sum()
print("Total Fraudulent Transactions:", fraud_count)



# Read the CSV file
data = pd.read_csv("data/transactions.csv")

# Display first 5 transactions
print("First 5 Transactions:")
print(data.head())

# Find average transaction amount
average = data["amount"].mean()
print("\nAverage Transaction Amount:", average)

# Find highest transaction amount
highest = data["amount"].max()
print("Highest Transaction Amount:", highest)

# Display only fraudulent transactions
fraud_data = data[data["fraud"] == 1]

print("\nFraudulent Transactions:")
print(fraud_data)


# Find transactions above Rs. 10000

high_amount = data[data["amount"] > 10000]

print("\nHigh Amount Transactions:")
print(high_amount)

# Find transactions using a new device

new_device_data = data[data["new_device"] == "Yes"]

print("\nTransactions From New Devices:")
print(new_device_data)

# Find transactions with more than 5 transactions in 5 minutes

frequent_data = data[data["transactions_in_5_min"] > 5]

print("\nFrequent Transactions:")
print(frequent_data)

# Fraud Detection using Rules
risk_scores = []
risk_levels = []
risk_reasons = []

for index, row in data.iterrows():

    risk_score = 0
    reasons = []

    if row["amount"] > 10000:
        risk_score = risk_score + 20
        reasons.append("High transaction amount")

    if row["new_beneficiary"] == "Yes":
        risk_score = risk_score + 20
        reasons.append("New beneficiary")

    if row["new_device"] == "Yes":
        risk_score = risk_score + 25
        reasons.append("New device")

    if row["transactions_in_5_min"] > 5:
        risk_score = risk_score + 35
        reasons.append("Frequent transactions")

    if risk_score >= 70:
        risk_level = "HIGH"
    elif risk_score >= 30:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    risk_scores.append(risk_score)
    risk_levels.append(risk_level)
    risk_reasons.append(", ".join(reasons))

print("Rows:", len(data))
print("Risk scores:", len(risk_scores))
print("Risk levels:", len(risk_levels))
print("Risk reasons:", len(risk_reasons))

data["risk_score"] = risk_scores
data["risk_level"] = risk_levels
data["risk_reasons"] = risk_reasons
# Display final results
print("\nUPI SENTINEL FRAUD DETECTION RESULTS")
print(data[["transaction_id", "risk_score",
            "risk_level", "risk_reasons"]])

# Save results into a new CSV file
data.to_csv("data/risk_results.csv", index=False)

print("\nResults saved successfully!")


