#part 1
#libaries
import pandas as pd
import numpy as np
import datetime as dt
import matplotlib.pyplot as plt

#load files
accountData = pd.read_csv('Account Data.csv')
accountHolderData = pd.read_csv('Account Holder Data.csv')
muleFlag = pd.read_csv('Mule Flag.csv')

# part 2 audit
for name, df in [("Accounts", accountData), ("Holders", accountHolderData), ("Flags",muleFlag)]:
    print(f'\n--- {name}: {df.shape[0]} rows, {df.shape[1]} columns ---')
    print(pd.DataFrame({"Missing": df.isna().sum(), "% filled": (df.notna().mean()*100).round(1)}))
    print("Duplicated rows: ", df.duplicated().sum())


# Key Findings

#The Identifier column is complete in all three files.
#Most other columns contain around 5% missing values.
#Account Holder Data contains 1045 rows compared to 1000 rows in the other files.
#Account Holder Data contains 45 duplicate identifiers.
#Account Data and Mule Flag contain no duplicate identifiers.
#The same set of 1000 identifiers appears across all files.
#There are 59 accounts flagged as mule accounts.
#There are 52 missing mule account flags.
#The three files can be linked using the Identifier column.

#part 3 cleaning

accountData = accountData.drop_duplicates()
accountHolderData = accountHolderData.drop_duplicates()
muleFlag = muleFlag.drop_duplicates()
print(accountHolderData["Identifier"].duplicated().sum())

#merge into a table
data = (accountData.merge(accountHolderData, on="Identifier",how="left",validate="one_to_one").merge(muleFlag, on="Identifier",how="left",validate="one_to_one").dropna(subset=["MuleAccount"]))
textCols = ["Gender","EmploymentStatus","MaritalStatus","OccupancyStatus", "HealthInsuranceStatus"]
data[textCols] = data[textCols].fillna("Unknown")

#part 4 columns
print(data["DateOfBirth"].head())
dob = pd.to_datetime(data["DateOfBirth"],errors="coerce")
today = dt.date.today()
hadNoBirthday = (dob.dt.month > today.month) | ((dob.dt.month == today.month) & (dob.dt.day > today.day))
data["Age"] = today.year - dob.dt.year - hadNoBirthday.astype(int)
print("Missing Ages: ", data["Age"].isna().sum())
print(data["Age"].describe())

data["AgeBand"] = pd.cut(data["Age"], bins=[0, 25, 35, 45, 55, 65, 120], right=False, labels=["Under 25","25-34","35-44","45-54","55-64","65+"])

bandCols = ["Income","CreditScore","AverageBalance","AccountLength","NumTransactions","LoanAmount","SocialMediaUsageHours"]
for col in bandCols:
    data[col + "Band"] = pd.qcut(data[col], q=4, duplicates="drop",labels=None)

#part 5 analysis

groupCols = ["AgeBand"] + textCols + [c + "Band" for c in bandCols]
results = []
for col in groupCols:
    summary = data.groupby(col, observed=True)["MuleAccount"].agg(["count","sum","mean"])
    print(f"\n{col}\n{summary}")
    for group, row in summary.iterrows():
        results.append({"Feature": col, "Group": str(group), "Accounts": row["count"], "Mules": row["sum"], "Rate %": round(row["mean"] *100,1)})

results = pd.DataFrame(results)
top = results[results["Accounts"] >=30].sort_values("Rate %", ascending=False).head(10)
print("\nHighest mule rates: \n", top.to_string(index=False))

#part 6 charts

axisLabels = {
    "AgeBand": "Age group (years)",
    "Gender": "Gender",
    "EmploymentStatus": "Employment status",
    "MaritalStatus": "Marital status",
    "OccupancyStatus": "Occupancy status",
    "HealthInsuranceStatus": "Health insurance status",
    "IncomeBand": "Income range",
    "CreditScoreBand": "Credit score range",
    "AverageBalanceBand": "Average balance range",
    "AccountLengthBand": "Account length range",
    "NumTransactionsBand": "Number of transactions",
    "LoanAmountBand": "Loan amount range",
    "SocialMediaUsageHoursBand": "Social media usage (hours)",
}

overall = data["MuleAccount"].mean() * 100
for col in top["Feature"].unique()[:4]:
    rates = data.groupby(col, observed=True)["MuleAccount"].mean() *100
    label = axisLabels.get(col,col)
    rates.plot(kind="bar", figsize=(8,5))
    plt.title(f"Mule rate by {label.lower()}")
    plt.xlabel(label)
    plt.ylabel("Mule rate (%)")
    plt.xticks(rotation=30, ha="right")
    plt.axhline(overall, color="red", linestyle="--", label=f"Overall ({overall:.1f}%)")
    plt.legend()
    plt.tight_layout()
    plt.show()


