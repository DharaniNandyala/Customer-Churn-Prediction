
import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")
print("Dataset shape:", df.shape)

# Clean data
df = df.drop_duplicates().copy()
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)
df = df.drop(columns=["customerID"], errors="ignore")
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
df = df.dropna(subset=["Churn"])

X = df.drop(columns=["Churn"])
y = df["Churn"].astype(int)

numeric = X.select_dtypes(include=["number"]).columns.tolist()
categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

classifiers = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

for name, classifier in classifiers.items():
    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    }

    results.append(metrics)
    trained_models[name] = pipeline
    print(metrics)

results_df = pd.DataFrame(results)
results_df.to_csv("outputs/model_comparison.csv", index=False)

# Select best model using ROC AUC
best_name = results_df.loc[
    results_df["ROC AUC"].idxmax(), "Model"
]
best_model = trained_models[best_name]
joblib.dump(best_model, "models/best_model.joblib")

best_predictions = best_model.predict(X_test)
best_probabilities = best_model.predict_proba(X_test)[:, 1]

best_metrics = {
    "Best Model": best_name,
    "Accuracy": float(accuracy_score(y_test, best_predictions)),
    "Precision": float(precision_score(
        y_test, best_predictions, zero_division=0
    )),
    "Recall": float(recall_score(
        y_test, best_predictions, zero_division=0
    )),
    "F1 Score": float(f1_score(
        y_test, best_predictions, zero_division=0
    )),
    "ROC AUC": float(roc_auc_score(y_test, best_probabilities))
}

with open("outputs/metrics.json", "w") as f:
    json.dump(best_metrics, f, indent=4)

# Churn distribution graph
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.tight_layout()
plt.savefig("outputs/churn_distribution.png")
plt.close()

# Model comparison graph
plt.figure(figsize=(7, 4))
sns.barplot(data=results_df, x="Model", y="ROC AUC")
plt.title("Model ROC AUC Comparison")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("outputs/model_comparison.png")
plt.close()

# Confusion matrix
cm = confusion_matrix(y_test, best_predictions)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

print("\nTraining completed!")
print("Best model:", best_name)
print("Metrics:", best_metrics)
print("Model saved in models/best_model.joblib")
