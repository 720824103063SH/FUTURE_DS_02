# ================================
# Customer Retention & Churn Analysis
# ================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# ================================
# Load Dataset
# ================================

df = pd.read_csv("dataset/churn_analysis.csv")

# ================================
# Display Dataset
# ================================

print("\nFirst 5 Rows:\n")
print(df.head())

print("\nDataset Info:\n")
print(df.info())

print("\nMissing Values:\n")
print(df.isnull().sum())

# ================================
# Data Cleaning
# ================================

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Remove null values
df.dropna(inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Remove customerID column
df.drop("customerID", axis=1, inplace=True)

# ================================
# Encode Categorical Columns
# ================================

le = LabelEncoder()

categorical_columns = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "Churn"
]

for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

# ================================
# Check Data Types
# ================================

print("\nData Types After Encoding:\n")
print(df.dtypes)

# ================================
# Features and Target
# ================================

X = df.drop("Churn", axis=1)

y = df["Churn"]

# ================================
# Train-Test Split
# ================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ================================
# Logistic Regression
# ================================

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

# ================================
# Decision Tree
# ================================

dt = DecisionTreeClassifier()

dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

# ================================
# Random Forest
# ================================

rf = RandomForestClassifier()

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

# ================================
# Accuracy Scores
# ================================

print("\nAccuracy Scores:\n")

print(
    "Logistic Regression Accuracy:",
    accuracy_score(y_test, y_pred_lr)
)

print(
    "Decision Tree Accuracy:",
    accuracy_score(y_test, y_pred_dt)
)

print(
    "Random Forest Accuracy:",
    accuracy_score(y_test, y_pred_rf)
)

# ================================
# Confusion Matrix
# ================================

cm = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/confusion_matrix.png")

plt.show()

# ================================
# Classification Report
# ================================

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred_rf))

# ================================
# Feature Importance
# ================================

feature_importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
)

feature_importance.sort_values(
    ascending=False
).plot(
    kind='bar',
    figsize=(10,5)
)

plt.title("Feature Importance")

plt.show()