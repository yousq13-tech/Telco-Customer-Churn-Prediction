
# ============================================================
# TELCO CUSTOMER CHURN PREDICTION
# Complete Data Mining and Machine Learning Project
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    silhouette_score,
    RocCurveDisplay
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

sns.set_style("whitegrid")
pd.set_option("display.max_columns", None)


# ============================================================
# 2. LOAD DATASET
# ============================================================

file_path = "/kaggle/input/telco-customer-churn/WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Alternative if the CSV is uploaded directly:
# file_path = "/kaggle/working/WA_Fn-UseC_-Telco-Customer-Churn.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(
        "Dataset not found. Check the CSV file path in Kaggle."
    )

df = pd.read_csv(file_path)

print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)
display(df.head())


# ============================================================
# 3. DATA UNDERSTANDING
# ============================================================

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
display(df.describe(include="all").T)

print("\nMissing Values:")
display(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nTarget Variable Distribution:")
display(df["Churn"].value_counts())

print("\nTarget Variable Percentages:")
display(df["Churn"].value_counts(normalize=True) * 100)


# ============================================================
# 4. DATA CLEANING
# ============================================================

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("Missing values after converting TotalCharges:")
print(df.isnull().sum())

# Remove duplicate records if any
df = df.drop_duplicates()

# Remove customer ID because it is an identifier
df = df.drop(columns=["customerID"])

# Separate numerical and categorical columns
numerical_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object"]
).drop(columns=["Churn"]).columns.tolist()

print("\nNumerical Columns:")
print(numerical_columns)

print("\nCategorical Columns:")
print(categorical_columns)


# ============================================================
# 5. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# Churn distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.show()


# Churn percentage
churn_percentage = df["Churn"].value_counts(normalize=True) * 100

plt.figure(figsize=(6, 6))
plt.pie(
    churn_percentage,
    labels=churn_percentage.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Percentage of Customer Churn")
plt.show()


# Monthly Charges distribution
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df,
    x="MonthlyCharges",
    hue="Churn",
    kde=True
)
plt.title("Monthly Charges by Churn")
plt.show()


# Tenure distribution
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    kde=True
)
plt.title("Customer Tenure by Churn")
plt.show()


# Contract type and churn
plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    x="Contract",
    hue="Churn"
)
plt.title("Churn by Contract Type")
plt.xticks(rotation=15)
plt.show()


# Monthly charges comparison
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)
plt.title("Monthly Charges Comparison")
plt.show()


# Correlation heatmap for numerical features
plt.figure(figsize=(10, 7))

correlation_data = df.select_dtypes(
    include=["int64", "float64"]
)

sns.heatmap(
    correlation_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.show()


# Churn rate by contract
contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print("\nChurn Rate by Contract (%):")
display(contract_churn)


# Average monthly charges by churn
print("\nAverage Monthly Charges by Churn:")
display(df.groupby("Churn")["MonthlyCharges"].mean())


# Average tenure by churn
print("\nAverage Tenure by Churn:")
display(df.groupby("Churn")["tenure"].mean())


# ============================================================
# 6. DATA PREPROCESSING
# ============================================================

# Convert target variable to binary values
X = df.drop(columns=["Churn"])
y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Identify feature columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()


# Numerical preprocessing
numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# Categorical preprocessing
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# Combine preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ============================================================
# 7. TRAIN AND TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# ============================================================
# 8. CLASSIFICATION MODEL 1: LOGISTIC REGRESSION
# ============================================================

logistic_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]
)

logistic_model.fit(X_train, y_train)

lr_predictions = logistic_model.predict(X_test)
lr_probabilities = logistic_model.predict_proba(X_test)[:, 1]

print("\nLOGISTIC REGRESSION RESULTS")

print("Accuracy:",
      accuracy_score(y_test, lr_predictions))

print("Precision:",
      precision_score(y_test, lr_predictions, zero_division=0))

print("Recall:",
      recall_score(y_test, lr_predictions, zero_division=0))

print("F1 Score:",
      f1_score(y_test, lr_predictions, zero_division=0))

print("ROC-AUC:",
      roc_auc_score(y_test, lr_probabilities))

print("\nClassification Report:")
print(classification_report(y_test, lr_predictions))


# Confusion Matrix
lr_cm = confusion_matrix(y_test, lr_predictions)

plt.figure(figsize=(6, 5))
sns.heatmap(
    lr_cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ============================================================
# 9. CLASSIFICATION MODEL 2: RANDOM FOREST
# ============================================================

rf_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42
        ))
    ]
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)
rf_probabilities = rf_model.predict_proba(X_test)[:, 1]

print("\nRANDOM FOREST RESULTS")

print("Accuracy:",
      accuracy_score(y_test, rf_predictions))

print("Precision:",
      precision_score(y_test, rf_predictions, zero_division=0))

print("Recall:",
      recall_score(y_test, rf_predictions, zero_division=0))

print("F1 Score:",
      f1_score(y_test, rf_predictions, zero_division=0))

print("ROC-AUC:",
      roc_auc_score(y_test, rf_probabilities))

print("\nClassification Report:")
print(classification_report(y_test, rf_predictions))


# Confusion Matrix
rf_cm = confusion_matrix(y_test, rf_predictions)

plt.figure(figsize=(6, 5))
sns.heatmap(
    rf_cm,
    annot=True,
    fmt="d",
    cmap="Greens"
)
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ============================================================
# 10. MODEL COMPARISON
# ============================================================

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],
    "Accuracy": [
        accuracy_score(y_test, lr_predictions),
        accuracy_score(y_test, rf_predictions)
    ],
    "Precision": [
        precision_score(y_test, lr_predictions, zero_division=0),
        precision_score(y_test, rf_predictions, zero_division=0)
    ],
    "Recall": [
        recall_score(y_test, lr_predictions, zero_division=0),
        recall_score(y_test, rf_predictions, zero_division=0)
    ],
    "F1 Score": [
        f1_score(y_test, lr_predictions, zero_division=0),
        f1_score(y_test, rf_predictions, zero_division=0)
    ],
    "ROC-AUC": [
        roc_auc_score(y_test, lr_probabilities),
        roc_auc_score(y_test, rf_probabilities)
    ]
})

print("\nMODEL COMPARISON:")
display(results.round(4))


# Plot model comparison
results_plot = results.set_index("Model")

results_plot.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Comparison of Machine Learning Models")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.show()


# ============================================================
# 11. ROC CURVE COMPARISON
# ============================================================

plt.figure(figsize=(8, 6))

RocCurveDisplay.from_predictions(
    y_test,
    lr_probabilities,
    name="Logistic Regression"
)

RocCurveDisplay.from_predictions(
    y_test,
    rf_probabilities,
    name="Random Forest"
)

plt.title("ROC Curve Comparison")
plt.show()


# ============================================================
# 12. K-MEANS CLUSTERING
# ============================================================

# Select numerical features for clustering
cluster_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

cluster_data = df[cluster_features].copy()

# Impute missing values
cluster_imputer = SimpleImputer(strategy="median")
cluster_data_imputed = cluster_imputer.fit_transform(cluster_data)

# Scale data
cluster_scaler = StandardScaler()
cluster_scaled = cluster_scaler.fit_transform(
    cluster_data_imputed
)


# Elbow Method and Silhouette Score
inertia_values = []
silhouette_values = []
k_values = range(2, 7)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(cluster_scaled)

    inertia_values.append(kmeans.inertia_)

    silhouette_values.append(
        silhouette_score(cluster_scaled, cluster_labels)
    )


# Elbow plot
plt.figure(figsize=(8, 5))
plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)
plt.title("Elbow Method for K-Means")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.show()


# Silhouette plot
plt.figure(figsize=(8, 5))
plt.plot(
    list(k_values),
    silhouette_values,
    marker="o"
)
plt.title("Silhouette Score for Different K Values")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.show()


# Display silhouette scores
silhouette_results = pd.DataFrame({
    "K": list(k_values),
    "Silhouette Score": silhouette_values
})

display(silhouette_results)


# Select K with the highest silhouette score
best_k = list(k_values)[
    np.argmax(silhouette_values)
]

print("Best K:", best_k)


# Train final K-Means model
final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["Cluster"] = final_kmeans.fit_predict(cluster_scaled)


# Cluster analysis
cluster_summary = df.groupby("Cluster").agg(
    Customer_Count=("Cluster", "count"),
    Average_Tenure=("tenure", "mean"),
    Average_Monthly_Charges=("MonthlyCharges", "mean"),
    Average_Total_Charges=("TotalCharges", "mean")
)

cluster_summary["Churn_Rate"] = (
    df.groupby("Cluster")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

print("\nK-MEANS CLUSTER SUMMARY:")
display(cluster_summary.round(2))


# Visualize clusters
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="tenure",
    y="MonthlyCharges",
    hue="Cluster",
    palette="viridis"
)

plt.title("Customer Segmentation Using K-Means")
plt.show()


# ============================================================
# 13. HYPERPARAMETER TUNING - LOGISTIC REGRESSION
# ============================================================

lr_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]
)

lr_parameters = {
    "classifier__C": [0.01, 0.1, 1, 10],
    "classifier__solver": ["liblinear", "lbfgs"]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

lr_grid = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

lr_grid.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION TUNING")
print("Best Parameters:", lr_grid.best_params_)
print("Best Cross-Validation F1:", lr_grid.best_score_)

best_lr = lr_grid.best_estimator_

tuned_lr_predictions = best_lr.predict(X_test)
tuned_lr_probabilities = best_lr.predict_proba(X_test)[:, 1]

print("Tuned Logistic Regression Test F1:",
      f1_score(y_test, tuned_lr_predictions))


# ============================================================
# 14. HYPERPARAMETER TUNING - RANDOM FOREST
# ============================================================

rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            class_weight="balanced",
            random_state=42
        ))
    ]
)

rf_parameters = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_features": ["sqrt", "log2"],
    "classifier__min_samples_leaf": [1, 2, 4]
}

rf_grid = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

rf_grid.fit(X_train, y_train)

print("\nRANDOM FOREST TUNING")
print("Best Parameters:", rf_grid.best_params_)
print("Best Cross-Validation F1:", rf_grid.best_score_)

best_rf = rf_grid.best_estimator_

tuned_rf_predictions = best_rf.predict(X_test)
tuned_rf_probabilities = best_rf.predict_proba(X_test)[:, 1]

print("Tuned Random Forest Test F1:",
      f1_score(y_test, tuned_rf_predictions))


# ============================================================
# 15. FINAL MODEL COMPARISON AFTER TUNING
# ============================================================

final_results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "Tuned Logistic Regression",
        "Tuned Random Forest"
    ],

    "Accuracy": [
        accuracy_score(y_test, lr_predictions),
        accuracy_score(y_test, rf_predictions),
        accuracy_score(y_test, tuned_lr_predictions),
        accuracy_score(y_test, tuned_rf_predictions)
    ],

    "Precision": [
        precision_score(y_test, lr_predictions, zero_division=0),
        precision_score(y_test, rf_predictions, zero_division=0),
        precision_score(y_test, tuned_lr_predictions, zero_division=0),
        precision_score(y_test, tuned_rf_predictions, zero_division=0)
    ],

    "Recall": [
        recall_score(y_test, lr_predictions, zero_division=0),
        recall_score(y_test, rf_predictions, zero_division=0),
        recall_score(y_test, tuned_lr_predictions, zero_division=0),
        recall_score(y_test, tuned_rf_predictions, zero_division=0)
    ],

    "F1 Score": [
        f1_score(y_test, lr_predictions, zero_division=0),
        f1_score(y_test, rf_predictions, zero_division=0),
        f1_score(y_test, tuned_lr_predictions, zero_division=0),
        f1_score(y_test, tuned_rf_predictions, zero_division=0)
    ],

    "ROC-AUC": [
        roc_auc_score(y_test, lr_probabilities),
        roc_auc_score(y_test, rf_probabilities),
        roc_auc_score(y_test, tuned_lr_probabilities),
        roc_auc_score(y_test, tuned_rf_probabilities)
    ]
})

print("\nFINAL MODEL PERFORMANCE:")
display(final_results.round(4))


# ============================================================
# 16. FEATURE IMPORTANCE - RANDOM FOREST
# ============================================================

# Get the fitted preprocessing and classifier steps
fitted_preprocessor = best_rf.named_steps["preprocessor"]
fitted_classifier = best_rf.named_steps["classifier"]

# Get transformed feature names
feature_names = fitted_preprocessor.get_feature_names_out()

# Get feature importance values
feature_importance = fitted_classifier.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": feature_importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES:")
display(importance_df.head(15))


# Plot feature importance
plt.figure(figsize=(10, 7))

sns.barplot(
    data=importance_df.head(15),
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Important Features - Random Forest")
plt.show()


# ============================================================
# 17. PREDICT CHURN FOR A NEW CUSTOMER
# ============================================================

# Create a sample customer using the original feature columns
new_customer = pd.DataFrame([{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
    "TotalCharges": 350.0
}])

# Make prediction using tuned Random Forest
new_prediction = best_rf.predict(new_customer)[0]
new_probability = best_rf.predict_proba(new_customer)[0][1]

print("\nNEW CUSTOMER PREDICTION")

if new_prediction == 1:
    print("Prediction: Customer is likely to churn.")
else:
    print("Prediction: Customer is likely to stay.")

print("Churn Probability:", round(new_probability * 100, 2), "%")


# ============================================================
# 18. SAVE RESULTS
# ============================================================

results.to_csv(
    "initial_model_comparison.csv",
    index=False
)

final_results.to_csv(
    "final_model_comparison.csv",
    index=False
)

cluster_summary.to_csv(
    "kmeans_cluster_summary.csv"
)

importance_df.to_csv(
    "random_forest_feature_importance.csv",
    index=False
)

print("\nAll result files have been saved successfully.")


# ============================================================
# END OF PROJECT
# ============================================================
