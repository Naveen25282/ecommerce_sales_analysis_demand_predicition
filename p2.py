#CustomerID,Gender,Age,Tenure,MonthlyCharge,TotalCharges,Complaints,UsageGB,PaymentDelay,Churn,,
#1,Male,22,12,500,6000,0,120,2,0,,
#2,Female,21,24,800,19500,4,300,1,0,,
#3,Male,35,6,1000,36500,3,80,0,1,,
#4,Male,42,48,2400,40000,0,120,0,0,,
#5,Female,26,5,650,5000,1,180,4,1,,
#6,Male,24,14,400,4000,2,260,2,0,,
#7,Female,40,21,700,12600,0,360,1,0,,
#8,Male,33,2,450,4500,5,200,0,1,,
#9,Female,29,33,1200,57200,0,390,1,0,,
#10,Male,38,28,750,17000,1,90,0,1,,
#11,Female,50,11,950,19000,2,55,2,1,.
# THE ABOVE DATA IS STORED IN A CSV FILE NAMED "telecom_churn.csv"
# AND USED FOR THE CUSTOMER SEGMENTATION AND CHURN PREDICTION PROJECT

# CUSTOMER SEGMENTATION & CHURN PREDICTION
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Libraries
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


#LOADING DATASET

# Read CSV file
df = pd.read_csv("telecom_churn.csv")

# Display first 5 rows
print("\nFIRST 5 RECORDS")
print(df.head())

#DATA PREPROCESSING

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Convert Gender column into numeric values
# Male = 1, Female = 0

encoder = LabelEncoder()
df["Gender"] = encoder.fit_transform(df["Gender"])

# Display updated dataset
print("\nUPDATED DATASET")
print(df.head())


# DATA ANALYSIS (EDA)

# Set graph style
sns.set(style="whitegrid")

# 1.Customer Demographics

plt.figure(figsize=(6,4))
sns.countplot(x='Gender', data=df)

plt.title("Gender Distribution")
plt.xlabel("Gender (0 = Female, 1 = Male)")
plt.ylabel("Count")
plt.show()

# 2. Usage Pattern Analysis

plt.figure(figsize=(8,5))
sns.scatterplot(x='UsageGB', y='MonthlyCharge', hue='Churn', data=df)

plt.title("Usage vs Monthly Charges")
plt.xlabel("Usage in GB")
plt.ylabel("Monthly Charges")
plt.show()

# 3. Churn Distribution

plt.figure(figsize=(6,4))
sns.countplot(x='Churn', data=df)

plt.title("Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Customers")
plt.show()

# DATA SCIENCE(ML) MODELS
# 1.K-MEANS CLUSTERING

# Select features for clustering
X_cluster = df[['Age', 'MonthlyCharge', 'UsageGB']]

# Create KMeans model
kmeans = KMeans(n_clusters=3, random_state=42)

# Fit model and predict clusters
df['Cluster'] = kmeans.fit_predict(X_cluster)

# Display cluster data
print("\nCUSTOMER CLUSTERS")
print(df[['CustomerID', 'Cluster']])

# Visualize clusters
plt.figure(figsize=(8,5))

sns.scatterplot(
    x=df['UsageGB'],
    y=df['MonthlyCharge'],
    hue=df['Cluster'],
    palette='Set1',
    s=100
)

plt.title("Customer Segmentation")
plt.xlabel("UsageGB")
plt.ylabel("Monthly Charges")
plt.show()

# CHURN PREDICTION

# Features (Input)
X = df[['Gender', 'Age', 'Tenure', 'MonthlyCharge',
        'TotalCharges', 'Complaints',
        'UsageGB', 'PaymentDelay']]

# Target (Output)
y = df['Churn']

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

#2. LOGISTIC REGRESSION MODEL

print("\nLOGISTIC REGRESSION MODEL")

# Create model
lr_model = LogisticRegression(max_iter=1000)

# Train model
lr_model.fit(X_train, y_train)

# Predict
lr_predictions = lr_model.predict(X_test)

# Accuracy
lr_accuracy = accuracy_score(y_test, lr_predictions)

print("Accuracy:", lr_accuracy)

# Confusion Matrix
print("\nConfusion Matrix")
print(confusion_matrix(y_test, lr_predictions))

# Classification Report
print("\nClassification Report")
print(classification_report(y_test, lr_predictions))

# 3.DECISION TREE MODEL

print("\nDECISION TREE MODEL")

# Create Decision Tree model
dt_model = DecisionTreeClassifier(random_state=42)

# Train model
dt_model.fit(X_train, y_train)

# Predict
dt_predictions = dt_model.predict(X_test)

# Accuracy
dt_accuracy = accuracy_score(y_test, dt_predictions)

print("Accuracy:", dt_accuracy)

# Confusion Matrix
print("\nConfusion Matrix")
print(confusion_matrix(y_test, dt_predictions))

# Classification Report
print("\nClassification Report")
print(classification_report(y_test, dt_predictions))


#HIGH RISK CUSTOMER IDENTIFICATION

# Predict churn probability using Logistic Regression
probabilities = lr_model.predict_proba(X)[:,1]

# Add probability column
df['ChurnProbability'] = probabilities

# Identify high-risk customers
high_risk = df[df['ChurnProbability'] > 0.5]

print("\nHIGH RISK CUSTOMERS")
print(high_risk[['CustomerID', 'ChurnProbability']])

# STEP 7: RETENTION STRATEGIES

print("\nRETENTION STRATEGIES")

for customer in high_risk['CustomerID']:
    print(f"Customer {customer}:")
    print("- Offer discount plans")
    print("- Improve customer support")
    print("- Provide loyalty rewards")
    print("- Reduce payment delays")
    print()

print("PROGRAM EXECUTED SUCCESSFULLY")