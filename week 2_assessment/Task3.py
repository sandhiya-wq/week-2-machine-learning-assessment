import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from sklearn.linear_model import (
    LogisticRegression, LinearRegression, Ridge, Lasso
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, silhouette_score

from xgboost import XGBClassifier


# CREATE SAMPLE DATASET


np.random.seed(42)

n = 200

df = pd.DataFrame({
    "age": np.random.randint(20, 60, n),
    "income": np.random.randint(20000, 100000, n),
    "credit_score": np.random.randint(300, 850, n),
    "employment": np.random.choice(
        ["Salaried", "Self-employed", "Business"], n
    ),
    "education": np.random.choice(
        ["School", "Graduate", "Postgraduate"], n
    )
})

df["loan_amount"] = (
    df["income"] * 0.25 +
    df["age"] * 100 +
    np.random.normal(0, 3000, n)
)

df["loan_status"] = (
    (df["income"] > 55000) |
    (df["credit_score"] > 650)
).astype(int)

print("Dataset created successfully!")
print("Dataset shape:", df.shape)

# PREPROCESSING


X = df.drop(columns=["loan_status", "loan_amount"])
y = df["loan_status"]

numeric_cols = ["age", "income", "credit_score"]
categorical_cols = ["employment", "education"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25,
    random_state=42, stratify=y_train
)

# REQUIREMENT 1
# FOUR CLASSIFIERS INSIDE PIPELINES


print("\n========== REQUIREMENT 1 ==========")
print("FOUR CLASSIFIERS")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        oob_score=True,
        bootstrap=True,
        random_state=42
    )
}

trained_models = {}

for name, classifier in models.items():

    pipe = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ])

    pipe.fit(X_train, y_train)

    predictions = pipe.predict(X_val)

    score = accuracy_score(y_val, predictions)

    trained_models[name] = pipe

    print("\n", name)
    print("Validation Accuracy:", round(score, 4))

    if name == "Random Forest":
        print("OOB Score:", round(
            pipe.named_steps["classifier"].oob_score_, 4
        ))

# XGBoost with early stopping

print("\nXGBoost Classifier")

xgb_preprocessor = clone(preprocessor)

X_train_xgb = xgb_preprocessor.fit_transform(X_train)
X_val_xgb = xgb_preprocessor.transform(X_val)

xgb_classifier = XGBClassifier(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    eval_metric="logloss",
    early_stopping_rounds=15,
    random_state=42
)

xgb_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", xgb_classifier)
])

xgb_pipeline.fit(
    X_train,
    y_train,
    classifier__eval_set=[(X_val_xgb, y_val)],
    classifier__verbose=False
)

xgb_predictions = xgb_pipeline.predict(X_val)

print("XGBoost Validation Accuracy:",
      round(accuracy_score(y_val, xgb_predictions), 4))

trained_models["XGBoost"] = xgb_pipeline

# REQUIREMENT 2
# PREDICT PROBABILITY FOR 5 ROWS


print("\n========== REQUIREMENT 2 ==========")
print("LOGISTIC REGRESSION PREDICT PROBA")

lr_model = trained_models["Logistic Regression"]

probabilities = lr_model.predict_proba(X_test.iloc[:5])
predictions = lr_model.predict(X_test.iloc[:5])

print("\nPrediction Probabilities:")
print(probabilities)

print("\nPredicted Classes:")
print(predictions)

print("\nActual Classes:")
print(y_test.iloc[:5].to_numpy())


# REQUIREMENT 3
# TOP 5 FEATURE IMPORTANCE


print("\n========== REQUIREMENT 3 ==========")
print("TOP 5 IMPORTANT FEATURES")

rf_model = trained_models["Random Forest"]

feature_names = (
    rf_model.named_steps["preprocessor"].get_feature_names_out()
)

rf_importance = rf_model.named_steps[
    "classifier"
].feature_importances_

rf_top = pd.Series(
    rf_importance, index=feature_names
).sort_values(ascending=False).head(5)

print("\nRandom Forest Top 5 Features:")
print(rf_top)

xgb_features = (
    xgb_pipeline.named_steps["preprocessor"].get_feature_names_out()
)

xgb_importance = xgb_pipeline.named_steps[
    "classifier"
].feature_importances_

xgb_top = pd.Series(
    xgb_importance, index=xgb_features
).sort_values(ascending=False).head(5)

print("\nXGBoost Top 5 Features:")
print(xgb_top)


# REQUIREMENT 4
# LINEAR REGRESSION, RIDGE AND LASSO


print("\n========== REQUIREMENT 4 ==========")
print("LINEAR REGRESSION AND REGULARIZATION")

X_reg = df[["age", "income", "credit_score"]]
y_reg = df["loan_amount"]

reg_scaler = StandardScaler()
X_reg_scaled = reg_scaler.fit_transform(X_reg)

reg_models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=100)
}

coefficients = {}

for name, reg_model in reg_models.items():

    reg_model.fit(X_reg_scaled, y_reg)

    pred = reg_model.predict(X_reg_scaled[:5])

    coefficients[name] = reg_model.coef_

    print("\n", name)
    print("Predicted Loan Amounts:", np.round(pred, 2))
    print("Coefficients:", np.round(reg_model.coef_, 3))

lasso_zeros = np.sum(
    np.isclose(reg_models["Lasso"].coef_, 0, atol=1e-8)
)

print("\nLasso Zero Coefficients:", lasso_zeros)

print("\nCoefficient Comparison:")
print(pd.DataFrame(
    coefficients,
    index=X_reg.columns
))


# REQUIREMENT 5
# K-MEANS CLUSTERING

print("\n========== REQUIREMENT 5 ==========")
print("K-MEANS CLUSTERING")

cluster_data = df[numeric_cols]

cluster_scaled = StandardScaler().fit_transform(cluster_data)

inertias = []
silhouette_scores = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(cluster_scaled)

    inertias.append(kmeans.inertia_)

    sil_score = silhouette_score(
        cluster_scaled, labels
    )

    silhouette_scores.append(sil_score)

    print(
        "K =", k,
        "| Inertia =", round(kmeans.inertia_, 2),
        "| Silhouette Score =", round(sil_score, 4)
    )

# Elbow curve

plt.figure(figsize=(8, 5))

plt.plot(
    range(2, 9),
    inertias,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("K-Means Elbow Curve")
plt.xticks(range(2, 9))
plt.grid(True)

plt.savefig("task3_elbow_curve.png")
plt.show()

# Best K using highest silhouette score

best_k = range(2, 9)[np.argmax(silhouette_scores)]

print("\nBest K:", best_k)

final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["Cluster"] = final_kmeans.fit_predict(cluster_scaled)

print("\nCluster Description:")
print(
    df.groupby("Cluster")[numeric_cols].mean().round(2)
)

print("\nTASK 3 COMPLETED SUCCESSFULLY!")