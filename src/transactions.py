import pandas as pd
data = pd.read_csv("transactions.csv")
print("UPI Transactions Data: ")

total = len(data)

print("Total Transactions:", total)

total_amt = data['amount'].sum()
print("Total Amount:", total_amt)

fraud_count = data['fraud'].sum()
print("Total Fraudulent Transactions:", fraud_count)
