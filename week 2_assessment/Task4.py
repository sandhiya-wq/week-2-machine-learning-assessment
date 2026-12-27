import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split, GridSearchCV, RandomizedSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_curve, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)

from sklearn.dummy import DummyRegressor
from sklearn.base import clone
from xgboost import XGBClassifier


# CREATE SAMPLE DATASET


np.random.seed(42)

n = 300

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
    (df["credit_score"] > 680)
).astype(int)

print("Dataset created successfully!")
print("Dataset shape:", df.shape)


# DATA PREPROCESSING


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

# Split into train, validation and test sets

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.20,
    random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval,
    test_size=0.25,
    random_state=42, stratify=y_trainval
)

print("\nData splitting completed!")


# REQUIREMENT 1
# CLASSIFICATION METRICS


print("\n========== REQUIREMENT 1 ==========")
print("CLASSIFICATION METRICS")

classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42
    )
}

trained_models = {}

for name, classifier in classifiers.items():

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    trained_models[name] = pipeline

    print("\nModel:", name)
    print("Accuracy:", round(
        accuracy_score(y_val, predictions), 4
    ))
    print("Precision:", round(
        precision_score(y_val, predictions, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y_val, predictions, zero_division=0), 4
    ))
    print("F1 Score:", round(
        f1_score(y_val, predictions, zero_division=0), 4
    ))
    print("Confusion Matrix:")
    print(confusion_matrix(y_val, predictions))

print("\nWhy accuracy can mislead:")
print(
    "In imbalanced datasets, a model can predict the majority "
    "class and still achieve high accuracy while missing "
    "many minority-class cases."
)
# REQUIREMENT 2
# ROC CURVES AND AUC


print("\n========== REQUIREMENT 2 ==========")
print("ROC CURVES AND AUC")

roc_models = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost"
]

plt.figure(figsize=(8, 6))

for name in roc_models:

    model = trained_models[name]

    probabilities = model.predict_proba(X_val)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_val, probabilities
    )

    auc_value = roc_auc_score(
        y_val, probabilities
    )

    print(name, "ROC-AUC:", round(auc_value, 4))

    plt.plot(
        fpr, tpr,
        label=f"{name} (AUC={auc_value:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves of 3 Models")
plt.legend()
plt.grid(True)

plt.savefig("task4_roc_curve.png")
plt.show()


# REQUIREMENT 3
# DECISION THRESHOLD WITH 75% RECALL


print("\n========== REQUIREMENT 3 ==========")
print("DECISION THRESHOLD")

best_name = max(
    roc_models,
    key=lambda name: roc_auc_score(
        y_val,
        trained_models[name].predict_proba(X_val)[:, 1]
    )
)

best_model = trained_models[best_name]

probabilities = best_model.predict_proba(X_val)[:, 1]

precision_values, recall_values, thresholds = (
    __import__(
        "sklearn.metrics", fromlist=["precision_recall_curve"]
    ).precision_recall_curve(y_val, probabilities)
)

valid_indices = np.where(recall_values[:-1] >= 0.75)[0]

if len(valid_indices) > 0:

    best_index = valid_indices[
        np.argmax(precision_values[valid_indices])
    ]

    threshold = thresholds[best_index]

    threshold_predictions = (
        probabilities >= threshold
    ).astype(int)

    print("Selected Model:", best_name)
    print("Selected Threshold:", round(threshold, 4))
    print("Recall:", round(
        recall_score(y_val, threshold_predictions), 4
    ))
    print("Precision:", round(
        precision_score(
            y_val, threshold_predictions, zero_division=0
        ), 4
    ))

else:
    print("No threshold achieved 75% recall.")


# REQUIREMENT 4
# HYPERPARAMETER TUNING


print("\n========== REQUIREMENT 4 ==========")
print("HYPERPARAMETER TUNING")

# Random Forest GridSearchCV

rf_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", RandomForestClassifier(
        random_state=42
    ))
])

rf_parameters = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 10, None],
    "classifier__min_samples_split": [2, 5]
}

rf_search = GridSearchCV(
    rf_pipeline,
    rf_parameters,
    cv=3,
    scoring="roc_auc",
    n_jobs=-1
)

rf_search.fit(X_train, y_train)

print("\nRandom Forest Best Parameters:")
print(rf_search.best_params_)

print("Random Forest Best CV Score:",
      round(rf_search.best_score_, 4))

# XGBoost RandomizedSearchCV

xgb_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    ))
])

xgb_parameters = {
    "classifier__n_estimators": [100, 150, 200, 250],
    "classifier__max_depth": [2, 3, 4, 5],
    "classifier__learning_rate": [0.03, 0.05, 0.1],
    "classifier__subsample": [0.8, 1.0],
    "classifier__colsample_bytree": [0.8, 1.0]
}

xgb_search = RandomizedSearchCV(
    xgb_pipeline,
    xgb_parameters,
    n_iter=15,
    cv=3,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1
)

xgb_search.fit(X_train, y_train)

print("\nXGBoost Best Parameters:")
print(xgb_search.best_params_)

print("XGBoost Best CV Score:",
      round(xgb_search.best_score_, 4))


# REQUIREMENT 5
# REGRESSION METRICS AND FINAL TEST


print("\n========== REQUIREMENT 5 ==========")
print("REGRESSION METRICS")

X_reg_train = X_trainval.copy()
X_reg_test = X_test.copy()

y_reg_train = df.loc[
    X_reg_train.index, "loan_amount"
]

y_reg_test = df.loc[
    X_reg_test.index, "loan_amount"
]

regression_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

regression_model.fit(X_reg_train, y_reg_train)

reg_predictions = regression_model.predict(X_reg_test)

baseline = DummyRegressor(strategy="mean")

baseline.fit(X_reg_train, y_reg_train)

baseline_predictions = baseline.predict(X_reg_test)

print("\nRegression Model:")
print("MAE:", round(
    mean_absolute_error(y_reg_test, reg_predictions), 2
))
print("RMSE:", round(
    np.sqrt(mean_squared_error(y_reg_test, reg_predictions)), 2
))
print("R-squared:", round(
    r2_score(y_reg_test, reg_predictions), 4
))

print("\nMean Baseline:")
print("MAE:", round(
    mean_absolute_error(y_reg_test, baseline_predictions), 2
))
print("RMSE:", round(
    np.sqrt(mean_squared_error(y_reg_test, baseline_predictions)), 2
))
print("R-squared:", round(
    r2_score(y_reg_test, baseline_predictions), 4
))

# Select best classifier using validation AUC
# and include tuned RF and XGBoost candidates.

candidate_models = {
    "Logistic Regression": trained_models["Logistic Regression"],
    "Decision Tree": trained_models["Decision Tree"],
    "Random Forest": rf_search.best_estimator_,
    "XGBoost": xgb_search.best_estimator_
}

best_name = max(
    candidate_models,
    key=lambda name: roc_auc_score(
        y_val,
        candidate_models[name].fit(
            X_train, y_train
        ).predict_proba(X_val)[:, 1]
    )
)

final_model = clone(candidate_models[best_name])

# Refit using training + validation data
final_model.fit(X_trainval, y_trainval)

# Evaluate the selected classifier ONCE on the test set

final_predictions = final_model.predict(X_test)
final_probabilities = final_model.predict_proba(X_test)[:, 1]

print("\nFINAL BEST MODEL:", best_name)
print("Final Test Accuracy:",
      round(accuracy_score(y_test, final_predictions), 4))
print("Final Test Precision:",
      round(precision_score(
          y_test, final_predictions, zero_division=0
      ), 4))
print("Final Test Recall:",
      round(recall_score(
          y_test, final_predictions, zero_division=0
      ), 4))
print("Final Test F1:",
      round(f1_score(
          y_test, final_predictions, zero_division=0
      ), 4))
print("Final Test ROC-AUC:",
      round(roc_auc_score(y_test, final_probabilities), 4))

print("\nTASK 4 COMPLETED SUCCESSFULLY!")