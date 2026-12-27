# WEEK 2 - DAY 2
# TASK 1: DECISION TREE

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. LOAD WINE DATASET

wine = load_wine()

X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# REQUIREMENT 1: COMPARE GINI AND ENTROPY

gini_model = DecisionTreeClassifier(
    criterion="gini", random_state=42
)

entropy_model = DecisionTreeClassifier(
    criterion="entropy", random_state=42
)

gini_model.fit(X_train, y_train)
entropy_model.fit(X_train, y_train)

print("\n--- GINI AND ENTROPY ACCURACY ---")

print("Gini Accuracy:", gini_model.score(X_test, y_test))
print("Entropy Accuracy:", entropy_model.score(X_test, y_test))

# REQUIREMENT 2: TUNE PARAMETERS

parameters = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 3, 4, 5, None],
    "min_samples_leaf": [1, 2, 3, 4, 5]
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    parameters,
    cv=5,
    scoring="accuracy"
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\n--- BEST PARAMETERS ---")
print("Best Parameters:", grid_search.best_params_)
print("Best CV Accuracy:", grid_search.best_score_)
print("Best Test Accuracy:", best_model.score(X_test, y_test))

# REQUIREMENT 3: PLOT DECISION TREE

plt.figure(figsize=(20, 10))

plot_tree(
    best_model,
    feature_names=wine.feature_names,
    class_names=wine.target_names,
    filled=True,
    rounded=True,
    max_depth=3
)

plt.title("Decision Tree - Wine Dataset")
plt.savefig("decision_tree.png", dpi=300, bbox_inches="tight")
plt.show()

# EXPLAIN FIRST TWO LEVELS OF SPLITS

print("\n--- FIRST TWO LEVELS OF SPLITS ---")

tree = best_model.tree_

for node in range(tree.node_count):
    if tree.children_left[node] != tree.children_right[node]:
        if node == 0 or node in [tree.children_left[0],
                                  tree.children_right[0]]:
            feature = wine.feature_names[tree.feature[node]]
            threshold = tree.threshold[node]
            print(f"{feature} <= {threshold:.3f}")

# REQUIREMENT 4: TOP 5 IMPORTANT FEATURES

importance = pd.DataFrame({
    "Feature": wine.feature_names,
    "Importance": best_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance", ascending=False
)

print("\n--- TOP 5 IMPORTANT FEATURES ---")
print(importance.head(5).to_string(index=False))

importance.head(5).to_csv(
    "feature_importance.csv", index=False
)

# REQUIREMENT 5: GINI IMPURITY EXPLANATION

print("\n--- GINI IMPURITY EXPLANATION ---")

print("1. Gini impurity measures how mixed the classes are.")
print("2. Lower Gini value means the node is more pure.")
print("3. Gini value 0 means all samples belong to one class.")

print("\nTASK 1 COMPLETED SUCCESSFULLY!")





# DISPLAY TOP 5 FEATURES

print("\nTOP 5 IMPORTANT FEATURES")

top_5 = importance.head(5)

print(top_5.to_string(index=False))

# SAVE TOP 5 FEATURES
top_5.to_csv("feature_importance.csv", index=False)

# DISPLAY GINI EXPLANATION

print("\nGINI IMPURITY EXPLANATION")

print("1. Gini impurity measures how mixed the classes are.")
print("2. Lower Gini value means the node is more pure.")
print("3. Gini value 0 means all samples belong to one class.")

print("\nTASK 1 COMPLETED SUCCESSFULLY!")
