import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from imblearn.over_sampling import SMOTE

# ======================
# Load Dataset
# ======================
data = pd.read_csv("data/telecom_churn.csv")

print(data.head())
print(data.info())

# ======================
# Data Cleaning
# ======================
data.drop("customerID", axis=1, inplace=True)

data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
data.dropna(inplace=True)

# ======================
# Churn Distribution
# ======================
churn_counts = data["Churn"].value_counts()
print("Churn Distribution:")
print(churn_counts)

plt.figure()
churn_counts.plot(kind="bar")
plt.title("Churn vs Non-Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Count")
plt.show()

# ======================
# Encode Categorical Features
# ======================
label_encoder = LabelEncoder()
for col in data.select_dtypes(include=["object"]).columns:
    data[col] = label_encoder.fit_transform(data[col])

# ======================
# Feature Engineering
# ======================
service_columns = [
    'PhoneService', 'MultipleLines', 'InternetService',
    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies'
]

data["TotalServices"] = data[service_columns].sum(axis=1)

# ======================
# Exploratory Analysis
# ======================
plt.figure()
data.boxplot(column="tenure", by="Churn")
plt.title("Tenure vs Churn")
plt.suptitle("")
plt.show()

plt.figure()
data.boxplot(column="MonthlyCharges", by="Churn")
plt.title("Monthly Charges vs Churn")
plt.suptitle("")
plt.show()

plt.figure()
data.groupby("Churn")["TotalServices"].mean().plot(kind="bar")
plt.title("Average Services by Churn")
plt.show()

print("Top Correlations with Churn:")
print(data.corr()["Churn"].sort_values(ascending=False).head(10))

# ======================
# FINAL FEATURE SELECTION
# ======================
SELECTED_FEATURES = [
    "tenure",
    "PhoneService",
    "InternetService",
    "Contract",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "TotalServices"
]

X = data[SELECTED_FEATURES]
y = data["Churn"]

# ======================
# Train-Test Split
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ======================
# Handle Imbalance using SMOTE
# ======================
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# ======================
# Scaling (For Logistic Regression)
# ======================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_resampled)
X_test_scaled = scaler.transform(X_test)

# ======================
# Model Training
# ======================
lr_model = LogisticRegression(class_weight="balanced", max_iter=1000)
lr_model.fit(X_train_scaled, y_train_resampled)

# 🔥 Threshold Tuning
lr_probs = lr_model.predict_proba(X_test_scaled)[:, 1]
threshold = 0.4
lr_pred = (lr_probs >= threshold).astype(int)

rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
)
rf_model.fit(X_train_resampled, y_train_resampled)
rf_pred = rf_model.predict(X_test)
rf_probs = rf_model.predict_proba(X_test)[:, 1]

gb_model = GradientBoostingClassifier(random_state=42)
gb_model.fit(X_train_resampled, y_train_resampled)
gb_pred = gb_model.predict(X_test)
gb_probs = gb_model.predict_proba(X_test)[:, 1]

# ======================
# Evaluation Function
# ======================
def evaluate_model(name, y_test, y_pred, y_prob):
    print(f"\n{name} Performance:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))

evaluate_model("Logistic Regression (Tuned)", y_test, lr_pred, lr_probs)
evaluate_model("Random Forest", y_test, rf_pred, rf_probs)
evaluate_model("Gradient Boosting", y_test, gb_pred, gb_probs)

# ======================
# Model Comparison
# ======================
results = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest", "Gradient Boosting"],
    "Accuracy": [
        accuracy_score(y_test, lr_pred),
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, gb_pred)
    ],
    "Precision": [
        precision_score(y_test, lr_pred),
        precision_score(y_test, rf_pred),
        precision_score(y_test, gb_pred)
    ],
    "Recall": [
        recall_score(y_test, lr_pred),
        recall_score(y_test, rf_pred),
        recall_score(y_test, gb_pred)
    ],
    "F1-Score": [
        f1_score(y_test, lr_pred),
        f1_score(y_test, rf_pred),
        f1_score(y_test, gb_pred)
    ],
    "ROC-AUC": [
        roc_auc_score(y_test, lr_probs),
        roc_auc_score(y_test, rf_probs),
        roc_auc_score(y_test, gb_probs)
    ]
})

print(results)

best_model_row = results.sort_values(by="F1-Score", ascending=False).iloc[0]
print("\nBest Performing Model:")
print(best_model_row)

# ======================
# Feature Importance
# ======================
feature_importance = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("Top Important Features:")
print(feature_importance)

# ======================
# Save BEST Model Automatically
# ======================
if best_model_row["Model"] == "Logistic Regression":
    final_model = lr_model
elif best_model_row["Model"] == "Random Forest":
    final_model = rf_model
else:
    final_model = gb_model

with open("model.pkl", "wb") as f:
    pickle.dump(final_model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

feature_columns = X_train.columns.tolist()
with open("feature_columns.pkl", "wb") as f:
    pickle.dump(feature_columns, f)

print("\nSaved feature columns:")
print(len(feature_columns), feature_columns)

print("\nModel, scaler, and feature columns saved successfully.")
