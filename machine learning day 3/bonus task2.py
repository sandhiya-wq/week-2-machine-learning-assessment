import numpy as np
import pandas as pd
import joblib

from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression


# CREATE CUSTOMER DATASET


X_data, y_data = make_classification(
    n_samples=200,
    n_features=4,
    n_informative=3,
    n_redundant=0,
    weights=[0.5, 0.5],
    flip_y=0.04,
    random_state=42
)

df = pd.DataFrame(
    X_data,
    columns=["age", "monthly_spend", "visits", "tenure"]
)

df["age"] = (35 + df["age"] * 8).round(0)
df["monthly_spend"] = (5000 + df["monthly_spend"] * 1200).round(0)
df["visits"] = np.maximum(0, (5 + df["visits"] * 2).round(0))
df["tenure"] = np.maximum(1, (12 + df["tenure"] * 5).round(0))

df["plan"] = np.where(df["visits"] >= 5, "premium", "basic")
df["churned"] = y_data

print("Customer Dataset:")
print(df.head())


# REQUIREMENT 1:
# BUILD COLUMN TRANSFORMER


numeric_features = [
    "age", "monthly_spend", "visits", "tenure"
]

categorical_features = ["plan"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

print("\nRequirement 1: ColumnTransformer created successfully")


# REQUIREMENT 2:
# CREATE PIPELINE WITH LOGISTIC REGRESSION


pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

print("\nRequirement 2: Pipeline created successfully")

# REQUIREMENT 3:
# 5-FOLD CROSS VALIDATION


X = df[numeric_features + categorical_features]
y = df["churned"]

scores = cross_val_score(
    pipeline,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\nRequirement 3: Cross Validation")
print("Fold accuracies:", scores)
print("Pipeline CV accuracy:",
      round(scores.mean(), 3), "+/-", round(scores.std(), 3))


# REQUIREMENT 4:
# FIT PIPELINE AND PREDICT 3 NEW RAW ROWS


pipeline.fit(X, y)

new_rows = pd.DataFrame([
    {
        "age": 28,
        "monthly_spend": 4500,
        "visits": 3,
        "tenure": 6,
        "plan": "basic"
    },
    {
        "age": 45,
        "monthly_spend": 9000,
        "visits": 8,
        "tenure": 24,
        "plan": "premium"
    },
    {
        "age": 35,
        "monthly_spend": 6000,
        "visits": 5,
        "tenure": 12,
        "plan": "gold"
    }
])

predictions = pipeline.predict(new_rows)

print("\nRequirement 4: Predictions for New Rows")
print("Predictions:", predictions)


# REQUIREMENT 5:
# SAVE AND LOAD PIPELINE USING JOBLIB


joblib.dump(pipeline, "churn_pipeline.joblib")

loaded_pipeline = joblib.load("churn_pipeline.joblib")

loaded_predictions = loaded_pipeline.predict(new_rows)

print("\nRequirement 5: Save and Load Pipeline")
print("Pipeline saved successfully")
print("Pipeline loaded successfully")
print("Loaded predictions:", loaded_predictions)

print("\nTASK 2 COMPLETED SUCCESSFULLY")







# BONUS CHALLENGE: POLYNOMIAL FEATURES

from sklearn.preprocessing import PolynomialFeatures

print("\nBONUS CHALLENGE: POLYNOMIAL FEATURES")

# Numeric pipeline with PolynomialFeatures
numeric_poly = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler", StandardScaler())
])

# Categorical pipeline
categorical_poly = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Column Transformer
preprocessor_poly = ColumnTransformer(transformers=[
    ("num", numeric_poly, numeric_features),
    ("cat", categorical_poly, categorical_features)
])

# Pipeline with Logistic Regression
poly_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor_poly),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Compare cross-validation accuracy
baseline_scores = cross_val_score(
    pipeline, X, y, cv=5, scoring="accuracy"
)

poly_scores = cross_val_score(
    poly_pipeline, X, y, cv=5, scoring="accuracy"
)

print("Original Pipeline Accuracy:",
      round(baseline_scores.mean(), 3))

print("Polynomial Pipeline Accuracy:",
      round(poly_scores.mean(), 3))

if poly_scores.mean() > baseline_scores.mean():
    print("Polynomial Features improved the accuracy.")
elif poly_scores.mean() < baseline_scores.mean():
    print("Polynomial Features decreased the accuracy.")
else:
    print("Polynomial Features did not change the accuracy.")

print("\nBONUS CHALLENGE COMPLETED")