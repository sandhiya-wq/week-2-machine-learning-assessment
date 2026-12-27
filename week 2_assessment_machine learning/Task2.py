import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


# 1. Create sample dataset


data = {
    "age": [25, 30, 35, np.nan, 45, 50, 28, 40, 32, 55,
            29, 38, 42, 48, 31, 36, 52, 27, 44, 33],
    "income": [25000, 30000, 45000, 50000, np.nan,
               60000, 28000, 55000, 35000, 70000,
               32000, 48000, 52000, 65000, 29000,
               42000, 68000, 26000, 58000, 38000],
    "loan_amount": [5000, 8000, 10000, 12000, 15000,
                    18000, 6000, 14000, 9000, 20000,
                    7000, 11000, 13000, 17000, 7500,
                    10500, 19000, 5500, 16000, 9500],
    "gender": ["Male", "Female", "Male", "Female", "Male",
               "Female", "Male", "Female", "Male", "Female",
               "Male", "Female", "Male", "Female", "Male",
               "Female", "Male", "Female", "Male", "Female"],
    "education": ["Graduate", "Postgraduate", "Graduate",
                  "School", "Postgraduate", "Graduate",
                  "School", "Graduate", "Postgraduate",
                  "Graduate", "School", "Graduate",
                  "Postgraduate", "Graduate", "School",
                  "Postgraduate", "Graduate", "School",
                  "Graduate", "Postgraduate"],
    "loan_date": pd.date_range("2025-01-01", periods=20, freq="30D"),
    "loan_status": [0, 1, 1, 0, 1, 1, 0, 1, 0, 1,
                    0, 1, 1, 1, 0, 1, 1, 0, 1, 0]
}

df = pd.DataFrame(data)


# 2. Feature Engineering


df["loan_date"] = pd.to_datetime(df["loan_date"])

# Date decomposition
df["loan_year"] = df["loan_date"].dt.year
df["loan_month"] = df["loan_date"].dt.month

# Interaction feature
df["income_loan_ratio"] = (
    df["income"] / df["loan_amount"]
)

# Log transformation
df["log_income"] = np.log1p(df["income"])

# Drop original date column
df.drop(columns=["loan_date"], inplace=True)


# 3. Separate X and y


X = df.drop("loan_status", axis=1)
y = df["loan_status"]

numeric_columns = [
    "age", "income", "loan_amount",
    "loan_year", "loan_month",
    "income_loan_ratio", "log_income"
]

categorical_columns = ["gender"]
ordinal_columns = ["education"]


# 4. SimpleImputer and KNNImputer


numeric_pipeline = Pipeline([
    ("imputer", KNNImputer(n_neighbors=3)),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=[["School", "Graduate", "Postgraduate"]]
    ))
])


# 5. ColumnTransformer and Pipeline


preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
    ("ordinal", ordinal_pipeline, ordinal_columns)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 6. Train and Cross Validation


scores = cross_val_score(
    model, X, y, cv=5, scoring="accuracy"
)

print("Cross Validation Scores:", scores)
print("Pipeline CV Accuracy:", round(scores.mean(), 2))


# 7. Fit Complete Pipeline


model.fit(X, y)


# 8. Save fitted pipeline


joblib.dump(model, "task2_pipeline.pkl")

print("\nPipeline saved successfully!")


# 9. Load fitted pipeline


loaded_model = joblib.load("task2_pipeline.pkl")

print("Pipeline loaded successfully!")


# 10. Predict 3 New Raw Rows


new_data = pd.DataFrame({
    "age": [26, 39, 46],
    "income": [30000, 50000, 65000],
    "loan_amount": [6000, 12000, 16000],
    "gender": ["Male", "Female", "Male"],
    "education": ["Graduate", "Postgraduate", "School"],
    "loan_date": pd.to_datetime([
        "2025-06-01", "2025-07-01", "2025-08-01"
    ])
})

# Apply the same feature engineering
new_data["loan_year"] = new_data["loan_date"].dt.year
new_data["loan_month"] = new_data["loan_date"].dt.month
new_data["income_loan_ratio"] = (
    new_data["income"] / new_data["loan_amount"]
)
new_data["log_income"] = np.log1p(new_data["income"])

new_data.drop(columns=["loan_date"], inplace=True)

predictions = loaded_model.predict(new_data)

print("\nPredictions for 3 new rows:", predictions)


# Display all 5 requirements

print("\n1. MISSING VALUE HANDLING")
print("SimpleImputer applied successfully")
print("KNNImputer applied successfully")

print("\n2. CATEGORICAL ENCODING")
print("OneHotEncoder applied successfully")
print("OrdinalEncoder applied successfully")

print("\n3. FEATURE ENGINEERING")
print("loan_year created")
print("loan_month created")
print("income_loan_ratio created")
print("log_income created")

print("\n4. COLUMN TRANSFORMER AND PIPELINE")
print("ColumnTransformer created successfully")
print("Pipeline created successfully")

print("\n5. CROSS VALIDATION")



# 6. MODEL TRAINING
print("\n6. MODEL TRAINING")
model.fit(X, y)
print("Model fitted successfully!")

# 7. SAVE PIPELINE
print("\n7. SAVE PIPELINE")
joblib.dump(model, "task2_pipeline.pkl")
print("Pipeline saved successfully!")

# 8. LOAD PIPELINE
print("\n8. LOAD PIPELINE")
loaded_model = joblib.load("task2_pipeline.pkl")
print("Pipeline loaded successfully!")

# 9. PREDICTION
print("\n9. PREDICTIONS FOR 3 NEW ROWS")
predictions = loaded_model.predict(new_data)
print("Predictions for 3 new rows:", predictions)

print("\nTASK 2 COMPLETED SUCCESSFULLY!")