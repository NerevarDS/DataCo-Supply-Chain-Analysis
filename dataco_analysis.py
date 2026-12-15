import pandas as pd
import matplotlib.pyplot as plt

## DATA LOADING 

# Load dataset
df = pd.read_csv("DataCoSupplyChainDataset.csv", encoding="latin1")

# Check first 5 rows
print(df.head())

# Check number of rows and columns
print(df.shape)

## DATA QUALITY CHECKS

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Check data types
print("\nData types:")
print(df.dtypes)

## DATA PREPARATION

# Convert order date to datetime
df["order date (DateOrders)"] = pd.to_datetime(
        df["order date (DateOrders)"],
        format="%m/%d/%Y %H:%M"
)

# Check data type update
print("\nOrder date data type:")
print (df["order date (DateOrders)"].dtype)

## TARGET VARIABLE

# Check late delivery risk values
print("\nLate delivery risk:")
print(df["Late_delivery_risk"].value_counts())

# Check percentages
print("\nLate delivery risk percentages:")
print(df["Late_delivery_risk"].value_counts(normalize=True) * 100)

## TARGET LEAKAGE CHECKS

# Compare delivery status against late delivery risk
print("\nDelivery status and late delivery risk:")
print(pd.crosstab(
    df["Delivery Status"],
    df["Late_delivery_risk"]
))

## EDA

# SHIPPING METHOD ANALYSIS

# Check late delivery risk by shipping method
print("\nLate delivery risk by shipping method:")

shipping_risk = df.groupby("Shipping Mode")["Late_delivery_risk"].mean() * 100

print(shipping_risk)

# Check number of records by shipping method
print("\nRecords by shipping method:")
print(df["Shipping Mode"].value_counts())

# Check average scheduled shipping days
print("\nAverage scheduled shipping days:")

print(
    df.groupby("Shipping Mode")["Days for shipment (scheduled)"].mean()
)

# PRODUCT CATEGORY ANALYSIS

# Check late delivery risk by product category
print("\nLate delivery risk by product category:")

category_risk = df.groupby("Category Name")["Late_delivery_risk"].mean() * 100

print(category_risk)

# Check number of records by product category
print("\nRecords by product category")
print(df["Category Name"].value_counts())

#Identify top 10 largest product categories
top_categories = df["Category Name"].value_counts().head(10)

print("\nTop 10 product categories:")
print(top_categories)

# Calculate late delivery risk for top 10 largest categories
top_category_risk = category_risk[top_categories.index]

print("\nLate delivery risk for top 10 categories:")
print(top_category_risk)

# REGIONAL ANALYSIS

# Check late delivery risk by region
print("\nLate delivery risk by region:")

region_risk = df.groupby("Order Region")["Late_delivery_risk"].mean() * 100

print(region_risk)

# Check number of records by region
print("\nRecords by region:")
print(df["Order Region"].value_counts())

# Identify top 10 largest regions
top_regions = df["Order Region"].value_counts().head(10)

print("\nTop 10 regions:")
print(top_regions)

# Check late delivery risk for 10 largest regions
top_region_risk = region_risk[top_regions.index]

print("\nLate delivery risk for top 10 regions:")
print(top_region_risk)

# Check rows for line items vs. top level order number splits
print("\nUnique Order ID:")
print(df["Order Id"].nunique())

print("Top Order Id row counts:")
print(df["Order Id"].value_counts().head(5))

## DATA VISUALISATION

# Late delivery risk by shipping method
plt.figure()
shipping_risk.plot(kind="bar")

plt.title("Late Delivery Risk by Shipping Method")
plt.xlabel("Shipping Method")
plt.ylabel("Late Delivery Risk (%)")

plt.xticks(rotation=70)
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig("Outputs/shipping_risk.png", dpi=300)
plt.close()

# Late delivery risk by product category
plt.figure()
top_category_risk.plot(kind="bar")

plt.title("Late Delivery Risk by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Late Delivery Risk (%)")

plt.xticks(rotation=70)
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig("Outputs/category_risk.png", dpi=300)
plt.close()

# Late delivery risk by region
plt.figure()
top_region_risk.plot(kind="bar")

plt.title("Late Delivery Risk by Region")
plt.xlabel("Order Region")
plt.ylabel("Late Delivery Risk (%)")

plt.xticks(rotation=70)
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig("Outputs/region_risk.png", dpi=300)
plt.close()

# Overall late delivery risk percentage
risk_pct = df["Late_delivery_risk"].value_counts(normalize=True).sort_index() * 100

plt.figure()
risk_pct.plot(kind="bar")

plt.title("Overall Late Delivery Risk")
plt.xlabel("Late Delivery Risk (0 = Not Late 1 - Late Risk)")
plt.ylabel("Percentage of Records (%)")

plt.xticks(rotation=70)
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig("Outputs/overall_risk.png", dpi=300)
plt.close()

## MODELLING PREPARATION

# Check numerical variables
print("\nNumerical variable summary:")

print(df[[
    "Sales",
    "Order Item Quantity"
]].describe())

## PREDICTIVE MODELLING

from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, recall_score, precision_score, f1_score, classification_report

# Target and order grouping (keeps line items of the same order together)
target = "Late_delivery_risk"
groups = df["Order Id"]

# Order-level / item-level features available at order placement
feature_cols = [
    "Shipping Mode",
    "Days for shipment (scheduled)",
    "Sales",
    "Order Item Quantity",
    "Category Name",
    "Order Region",
    "Market",
    "Customer Segment"
]

X = df[feature_cols].copy()
y = df[target].copy()

# Split 80/20 by Order Id to prevent order leakage across train and test
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups=groups))

X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()
y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()

# Convert text categories into dummy columns and align test columns to train
X_train_enc = pd.get_dummies(X_train, drop_first=True)
X_test_enc = pd.get_dummies(X_test, drop_first=True)
X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

# Scale numerical features for Logistic Regression
scaler = StandardScaler()

X_train_scaled = X_train_enc.copy()
X_test_scaled = X_test_enc.copy()

numeric_cols = ["Days for shipment (scheduled)", "Sales", "Order Item Quantity"]

X_train_scaled[numeric_cols] = scaler.fit_transform (X_train_enc[numeric_cols])
X_test_scaled[numeric_cols] = scaler.transform(X_test_enc[numeric_cols])

# Baseline model: Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_preds = lr.predict(X_test_scaled)

# Comparison model: Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train_enc, y_train)
rf_preds = rf.predict(X_test_enc)

# Evaluate with late-delivery recall (class 1) as primary metric
for name, preds in [("Logistic Regression", lr_preds), ("Random Forest", rf_preds)]:
    print(f"\n--- {name} ---")
    print("Recall (Late=1):", round(recall_score(y_test, preds, pos_label=1), 4))
    print("Precision (Late=1):", round(precision_score(y_test, preds, pos_label=1), 4))
    print("F1 (Late=1):", round(f1_score(y_test, preds, pos_label=1), 4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds))

# Top 10 most important features from Random Forest
importances = pd.Series(rf.feature_importances_, index=X_train_enc.columns)
print("\nTop 10 Random Forest features:")
print(importances.sort_values(ascending=False).head(10))

# Visualisation of Random Forest top 10 features
plt.figure()
importances.sort_values(ascending=False).head(10).plot(kind="bar")

plt.title("Top 10 Most Important Features from Random Forest")
plt.xlabel("Feature")
plt.ylabel("Importance Score")

plt.xticks(rotation=100)
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig("Outputs/Random_Forest_Top10_Features.png", dpi=300)
plt.close()