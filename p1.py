#Date,Product,Region,Sales,Quantity
#2026-01-01,MOBILE,EAST,50000,6
#2026-01-02,TABLET,WEST,55200,8
#2026-01-03,EARBUDS,NORTH,42000,10
#2026-01-04,LAPTOP,SOUTH,33330,20
#2026-01-05,DESKTOP,NORTH,20000,6
#2026-01-06,MOBILE,EAST,35246,3
#2026-01-07,TABLET,SOUTH,18023,8
#2026-01-08,LAPTOP,WEST,26000,7
#2026-01-09,MOBILE,SOUTH,49000,8
#2026-01-10,LAPTOP,EAST,52100,9
#2026-01-11,TABLET,WEST,46200,4
#2026-01-12,EARBUDS,SOUTH,34600,2
#2026-01-13,DESKTOP,NORTH,21000,9
# THE ABOVE DATA IS STORED IN A CSV FILE NAMED "ecommerce_data_2.csv"
# AND USED FOR THE E-COMMERCE SALES ANALYSIS AND DEMAND PREDICTION PROJECT
#===================================================
#E- COMMERCE SALES ANALYSIS AND DEMAND PREDICTION
#===================================================

import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns
# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# LOAD DATASET

# Read CSV file
df = pd.read_csv("ecommerce_data_2.csv")

df.rename(columns={
    "DATE": "Date",
    "PRODUCT": "Product",
    "REGION": "Region",
    "SALES": "Sales",
    "QUANTITY": "Quantity"
}, inplace=True)
df.columns = df.columns.str.capitalize()

df.dropna(inplace=True)

df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.month
# Display first 5 rows
print("\nFIRST 5 RECORDS")
print(df.head())

# BASIC INFORMATION

print("\nDATA INFORMATION")
print(df.info())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nSTATISTICAL SUMMARY")
print(df.describe())

# DATA PREPROCESSING

# Convert Date column into datetime format
df['Date'] = pd.to_datetime(df['Date'])

# Extract month from date
df['Month'] = df['Date'].dt.month


# EXPLORATORY DATA ANALYSIS (EDA)

# ---------- 1 SALES TREND OVER TIME ----------

plt.figure(figsize=(10, 5))

sales_trend = df.groupby('Date')['Sales'].sum()

sales_trend.plot(marker='o')

plt.title("Sales Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.grid(True)

plt.show()

# ---------- 2 TOP SELLING PRODUCTS ----------

plt.figure(figsize=(8, 5))

top_products = df.groupby('Product')['Sales'].sum()

sns.barplot(
    x=top_products.index,
    y=top_products.values
)

plt.title("Top Selling Products")
plt.xlabel("Product")
plt.ylabel("Total Sales")

plt.show()

# ---------- 3 REGION-WISE PERFORMANCE ----------

plt.figure(figsize=(8, 5))

region_sales = df.groupby('Region')['Sales'].sum()

sns.barplot(
    x=region_sales.index,
    y=region_sales.values
)

plt.title("Region-wise Sales Performance")
plt.xlabel("Region")
plt.ylabel("Total Sales")

plt.show()

# ---------- 4 SEASONAL DEMAND PATTERNS ----------

plt.figure(figsize=(8, 5))

monthly_sales = df.groupby('Month')['Sales'].sum()

sns.lineplot(
    x=monthly_sales.index,
    y=monthly_sales.values,
    marker='o'
)

plt.title("Monthly Seasonal Demand")
plt.xlabel("Month")
plt.ylabel("Sales")

plt.show()

# MACHINE LEARNING:

# Features (Input)
X = df[['Month', 'Quantity']]

# Target (Output)
y = df['Sales']

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 1.LINEAR REGRESSION MODEL

print("\nLINEAR REGRESSION MODEL")

lr_model = LinearRegression()

# Train model
lr_model.fit(X_train,y_train)

# Predictions
lr_predictions = lr_model.predict(X_test)

# Evaluation
lr_mae = mean_absolute_error(y_test, lr_predictions)
lr_r2 = r2_score(y_test, lr_predictions)

print("Mean Absolute Error:", lr_mae)
print("R2 Score:", lr_r2)

# 2.RANDOM FOREST REGRESSOR

print("\nRANDOM FOREST REGRESSOR MODEL")

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
rf_model.fit(X_train, y_train)

# Predictions
rf_predictions = rf_model.predict(X_test)

# Evaluation
rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_r2 = r2_score(y_test, rf_predictions)

print("Mean Absolute Error:", rf_mae)
print("R2 Score:", rf_r2)

# FUTURE DEMAND PREDICTION

# Example future data
future_data = pd.DataFrame({
    'Month': [2, 3, 4],
    'Quantity': [8, 12, 15]
})

# Predict future sales using Random Forest
future_predictions = rf_model.predict(future_data)

print("\nFUTURE DEMAND PREDICTIONS")

for i in range(len(future_predictions)):
    print(
        f"Month: {future_data['Month'][i]}, "
        f"Quantity: {future_data['Quantity'][i]}, "
        f"Predicted Sales: {future_predictions[i]:.2f}"
    )

# BUSINESS INSIGHTS

print("\nBUSINESS INSIGHTS")

best_product = top_products.idxmax()
best_region = region_sales.idxmax()

print(f"Top Selling Product: {best_product}")
print(f"Best Performing Region: {best_region}")

print("\nProject Executed Successfully!")