# TASK 2 - SCALING

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


# REQUIREMENT 1: STANDARD SCALER


print("\nREQUIREMENT 1: STANDARD SCALER")

data = pd.DataFrame({
    'age': [22, 25, 30, 35, 40, 45, 50, 55, 60, 28],
    'income': [25000, 30000, 40000, 50000, 60000,
               65000, 70000, 80000, 90000, 35000]
})

scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

print("Standard Scaled Data:")
print(scaled_data)

print("Mean:", scaled_data.mean(axis=0))
print("Standard Deviation:", scaled_data.std(axis=0))

# REQUIREMENT 2: MIN MAX SCALER


print("\nREQUIREMENT 2: MIN MAX SCALER")

minmax_scaler = MinMaxScaler()
minmax_data = minmax_scaler.fit_transform(data)

print("MinMax Scaled Data:")
print(minmax_data)

print("Minimum:", minmax_data.min(axis=0))
print("Maximum:", minmax_data.max(axis=0))

# LOAD BREAST CANCER DATASET


cancer = load_breast_cancer()
X = cancer.data
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



# REQUIREMENT 3: KNN WITH AND WITHOUT SCALING


print("\nREQUIREMENT 3: KNN CLASSIFIER")

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

accuracy_without = knn.score(X_test, y_test)

standard_scaler = StandardScaler()

X_train_scaled = standard_scaler.fit_transform(X_train)
X_test_scaled = standard_scaler.transform(X_test)

knn_scaled = KNeighborsClassifier(n_neighbors=5)
knn_scaled.fit(X_train_scaled, y_train)

accuracy_with = knn_scaled.score(X_test_scaled, y_test)

print("KNN without scaling:", round(accuracy_without, 4))
print("KNN with scaling:", round(accuracy_with, 4))



# REQUIREMENT 4: DECISION TREE WITH AND WITHOUT SCALING


print("\nREQUIREMENT 4: DECISION TREE")

tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)

tree_accuracy_without = tree.score(X_test, y_test)

tree_scaled = DecisionTreeClassifier(random_state=42)
tree_scaled.fit(X_train_scaled, y_train)

tree_accuracy_with = tree_scaled.score(X_test_scaled, y_test)

print("Decision Tree without scaling:",
      round(tree_accuracy_without, 4))

print("Decision Tree with scaling:",
      round(tree_accuracy_with, 4))

print("Decision tree predictions are generally unchanged by scaling.")



# REQUIREMENT 5: FIT SCALER ON TRAINING DATA ONLY

print("\nREQUIREMENT 5: AVOID DATA LEAKAGE")

scaler = StandardScaler()

X_train_final = scaler.fit_transform(X_train)
X_test_final = scaler.transform(X_test)

print("Training data scaled successfully")
print("Testing data scaled successfully")

print("Training shape:", X_train_final.shape)
print("Testing shape:", X_test_final.shape)

print("\nTASK 2 COMPLETED SUCCESSFULLY")
