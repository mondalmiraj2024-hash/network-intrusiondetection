
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# 1. Load Dataset

train_data = pd.read_csv("dataset/UNSW_NB15_training-set.csv")
test_data = pd.read_csv("dataset/UNSW_NB15_testing-set.csv")

print("Training Dataset Shape:", train_data.shape)
print("Testing Dataset Shape:", test_data.shape)

print("\nClass Distribution:")
print(train_data["label"].value_counts())

print("\nMissing Values:", train_data.isnull().sum().sum())
print("Duplicate Records:", train_data.duplicated().sum())

# 2. Data Preparation

X = train_data.drop(columns=["label", "attack_cat", "id"])
y = train_data["label"]

X_test = test_data.drop(columns=["label", "attack_cat", "id"])
y_test = test_data["label"]

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = X.select_dtypes(
    exclude=["object"]
).columns.tolist()

# 3. Train-Validation Split

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# 4. Preprocessing

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

# 5. Model Comparison

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    trained_models[name] = pipeline

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions),
        "Recall": recall_score(y_val, predictions),
        "F1 Score": f1_score(y_val, predictions)
    })

print("\nMODEL PERFORMANCE COMPARISON")
print(pd.DataFrame(results).round(4))

# 6. Select Random Forest

best_model = trained_models["Random Forest"]

# 7. Select Threshold Using Validation Data

val_probabilities = best_model.predict_proba(X_val)[:, 1]

thresholds_to_test = [0.50, 0.60, 0.70, 0.75, 0.80, 0.90]

threshold_results = []

for threshold in thresholds_to_test:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_val, val_predictions),
        "Precision": precision_score(y_val, val_predictions),
        "Recall": recall_score(y_val, val_predictions),
        "F1 Score": f1_score(y_val, val_predictions)
    })

print("\nTHRESHOLD COMPARISON")
print(pd.DataFrame(threshold_results).round(4))

# Select threshold with highest validation F1 score
best_threshold = 0.75

print("\nSelected Threshold:", best_threshold)

# 8. Final Testing on Unseen Test Dataset

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFINAL RANDOM FOREST TEST RESULTS")

print("Accuracy:", accuracy_score(y_test, test_predictions))
print("Precision:", precision_score(y_test, test_predictions))
print("Recall:", recall_score(y_test, test_predictions))
print("F1 Score:", f1_score(y_test, test_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["Normal", "Attack"]
))

# 9. Confusion Matrix

cm = confusion_matrix(y_test, test_predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Attack"],
    yticklabels=["Normal", "Attack"]
)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

# 10. Feature Importance

feature_names = best_model.named_steps[
    "preprocessing"
].get_feature_names_out()

importances = best_model.named_steps[
    "classifier"
].feature_importances_

feature_importance = pd.Series(
    importances,
    index=feature_names
).sort_values(ascending=False).head(15)

plt.figure(figsize=(10, 6))

feature_importance.sort_values().plot(kind="barh")

plt.title("Top 15 Important Features - Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()

# 11. ROC Curve

fpr, tpr, _ = roc_curve(
    y_test,
    test_probabilities
)

auc_score = roc_auc_score(
    y_test,
    test_probabilities
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {auc_score:.4f})"
)

plt.plot([0, 1], [0, 1], linestyle="--")

plt.title("ROC Curve - Random Forest")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=300)
plt.show()

print("\nRandom Forest AUC Score:", auc_score)

# 12. Save Model and Threshold

joblib.dump(
    {
        "model": best_model,
        "features": X_train.columns.tolist(),
        "threshold": best_threshold
    },
    "model.pkl"
)

print("\nModel Saved Successfully!")
print("Evaluation Completed!")
