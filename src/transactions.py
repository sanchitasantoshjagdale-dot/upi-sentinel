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

