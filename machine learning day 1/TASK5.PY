# BONUS CHALLENGE: THRESHOLD VS POSITIVE PREDICTIONS

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Logistic Regression
model = LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)

# Get probabilities for positive class (class 1)
probabilities = model.predict_proba(X_test)[:, 1]

# Threshold values
thresholds = np.arange(0.1, 1.0, 0.1)

positive_counts = []

print("\nBONUS CHALLENGE: THRESHOLD ANALYSIS")
print("-----------------------------------")

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)
    count = np.sum(predictions == 1)
    positive_counts.append(count)

    print(f"Threshold: {threshold:.1f} | Positive Predictions: {count}")

# Plot graph
plt.figure(figsize=(8, 5))
plt.plot(thresholds, positive_counts, marker='o')

plt.title("Threshold vs Positive Predictions")
plt.xlabel("Decision Threshold")
plt.ylabel("Number of Positive Predictions")
plt.xticks(thresholds)
plt.grid(True)

plt.savefig("task2_bonus_graph.png")
plt.show()

print("\nGraph saved successfully!")


