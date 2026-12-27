# LOGISTIC REGRESSION AND PROBABILITIES

import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# REQUIREMENT 1:
# Binary Logistic Regression on Breast Cancer Dataset

cancer = load_breast_cancer()

X = cancer.data
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nREQUIREMENT 1: BINARY LOGISTIC REGRESSION")
print("Dataset: Breast Cancer")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Accuracy:", round(accuracy, 4))


# REQUIREMENT 2:
# Predict probabilities for first 5 test rows

probabilities = model.predict_proba(X_test[:5])
predicted_labels = model.predict(X_test[:5])

probability_table = pd.DataFrame({
    "Actual": y_test[:5],
    "Predicted": predicted_labels,
    "P(Malignant)": probabilities[:, 0],
    "P(Benign)": probabilities[:, 1]
})

print("\nREQUIREMENT 2: FIRST 5 TEST ROW PROBABILITIES")
print(probability_table.round(4).to_string(index=False))


# REQUIREMENT 3:
# Change decision threshold from 0.5 to 0.3

all_probabilities = model.predict_proba(X_test)[:, 1]

pred_05 = (all_probabilities >= 0.5).astype(int)
pred_03 = (all_probabilities >= 0.3).astype(int)

print("\nREQUIREMENT 3: THRESHOLD COMPARISON")
print("Threshold 0.5:", np.sum(pred_05))
print("Threshold 0.3:", np.sum(pred_03))
print("Changed predictions:", np.sum(pred_05 != pred_03))

threshold_table = pd.DataFrame({
    "Actual": y_test[:5],
    "Prediction_0.5": pred_05[:5],
    "Prediction_0.3": pred_03[:5]
})

print(threshold_table.to_string(index=False))


# REQUIREMENT 4:
# Multi-class Logistic Regression on Iris Dataset

iris = load_iris()

X_iris = iris.data
y_iris = iris.target

X_train_iris, X_test_iris, y_train_iris, y_test_iris = train_test_split(
    X_iris, y_iris,
    test_size=0.2,
    random_state=42,
    stratify=y_iris
)

iris_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

iris_model.fit(X_train_iris, y_train_iris)

iris_probabilities = iris_model.predict_proba(X_test_iris[:3])

iris_table = pd.DataFrame(
    iris_probabilities,
    columns=iris.target_names
)

iris_table.insert(
    0, "Flower",
    ["Flower 1", "Flower 2", "Flower 3"]
)

print("\nREQUIREMENT 4: IRIS PROBABILITY TABLE")
print(iris_table.round(4).to_string(index=False))


# REQUIREMENT 5:
# Explain why probabilities are useful

print("\nREQUIREMENT 5: IMPORTANCE OF PROBABILITIES")
print("1. Probabilities show the confidence of a prediction.")
print("2. They help compare different possible classes.")
print("3. They allow us to change decision thresholds.")