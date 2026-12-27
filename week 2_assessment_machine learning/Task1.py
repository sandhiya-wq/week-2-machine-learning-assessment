#TASK 1: CONCEPTS, SPLITS AND LEAKAGE

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Load dataset

import glob

files = glob.glob("**/*Telco*.csv", recursive=True)
print("Found files:", files)

df = pd.read_csv(files[0])

print("\nDATASET DETAILS")
print(df.head())
print("Shape:", df.shape)

# Replace target with your actual binary target column

X = df.drop(["Churn", "customerID"], axis=1)
y = df["Churn"].map({"Yes": 1, "No": 0})

# REQUIREMENT 1: TRAIN, VALIDATION AND TEST SPLIT

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25, random_state=42, stratify=y_train_val
)

print("\nREQUIREMENT 1: DATA SPLIT")
print("Train:", len(X_train), round(len(X_train)/len(df)*100, 2), "%")
print("Validation:", len(X_val), round(len(X_val)/len(df)*100, 2), "%")
print("Test:", len(X_test), round(len(X_test)/len(df)*100, 2), "%")

# PREPROCESSING
numeric_features = X_train.select_dtypes(include=np.number).columns.tolist()
categorical_features = X_train.select_dtypes(exclude=np.number).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# REQUIREMENT 2: DECISION TREE OVERFITTING

print("\nREQUIREMENT 2: DECISION TREE")

depths = [1, 3, 5, 10, None]
train_scores = []
val_scores = []

for depth in depths:
    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth, random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    val_acc = accuracy_score(y_val, model.predict(X_val))

    train_scores.append(train_acc)
    val_scores.append(val_acc)

    print("Depth:", depth,
          "Train Accuracy:", round(train_acc, 3),
          "Validation Accuracy:", round(val_acc, 3))

# Plot graph
plt.figure(figsize=(8, 5))
plt.plot([str(d) for d in depths], train_scores, marker="o",
         label="Training Accuracy")
plt.plot([str(d) for d in depths], val_scores, marker="o",
         label="Validation Accuracy")
plt.xlabel("Maximum Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree Overfitting")
plt.legend()
plt.grid()
plt.show()

# REQUIREMENT 3: 5-FOLD CROSS VALIDATION

print("\nREQUIREMENT 3: LOGISTIC REGRESSION")

logistic_model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

cv_scores = cross_val_score(
    logistic_model, X_train, y_train, cv=5, scoring="accuracy"
)

print("CV Scores:", np.round(cv_scores, 3))
print("Mean Accuracy:", round(cv_scores.mean(), 3))
print("Standard Deviation:", round(cv_scores.std(), 3))

# REQUIREMENT 4: DATA LEAKAGE

print("\nREQUIREMENT 4: DATA LEAKAGE")

numeric_X = X.select_dtypes(include=np.number)

# Incorrect scaling: before splitting
imputer_bad = SimpleImputer(strategy="median")
scaler_bad = StandardScaler()

X_bad = scaler_bad.fit_transform(
    imputer_bad.fit_transform(numeric_X)
)

print("Incorrect scaling completed")

# Correct scaling: split first
X_train_num, X_test_num, y_train_num, y_test_num = train_test_split(
    numeric_X, y, test_size=0.20,
    random_state=42, stratify=y
)

imputer_good = SimpleImputer(strategy="median")
X_train_imp = imputer_good.fit_transform(X_train_num)
X_test_imp = imputer_good.transform(X_test_num)

scaler_good = StandardScaler()
X_train_scaled = scaler_good.fit_transform(X_train_imp)
X_test_scaled = scaler_good.transform(X_test_imp)

print("Correct scaling completed")

print("Explanation: Data leakage occurs when test data information")
print("is used during training. Split first, then fit preprocessing")
print("only on training data.")

# REQUIREMENT 5: CLASSIFY FOUR PROBLEMS

print("\nREQUIREMENT 5: PROBLEM CLASSIFICATION")

problems = {
    "Spam Detection": "Supervised Learning",
    "Customer Segmentation": "Unsupervised Learning",
    "House Price Prediction": "Supervised Learning",
    "Anomaly Detection": "Unsupervised Learning"
}

for problem, category in problems.items():
    print(problem, ":", category)

# ML WORKFLOW IN 7 STEPS

print("\nMACHINE LEARNING WORKFLOW")

steps = [
    "1. Data Collection",
    "2. Data Preprocessing",
    "3. Exploratory Data Analysis",
    "4. Feature Engineering",
    "5. Model Training",
    "6. Model Evaluation",
    "7. Model Deployment"
]

for step in steps:
    print(step)

print("\nTASK 1 COMPLETED SUCCESSFULLY!")
