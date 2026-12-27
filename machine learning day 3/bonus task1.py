# BONUS CHALLENGE: ROBUST SCALER

import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler

# Create data with outliers
data_outliers = pd.DataFrame({
    "age": [22, 25, 28, 30, 32, 35, 38, 40, 42, 100],
    "income": [25000, 28000, 30000, 32000, 35000,
               38000, 40000, 42000, 45000, 200000]
})

print("Original Data with Outliers:")
print(data_outliers)

# Apply StandardScaler
standard_scaler = StandardScaler()
standard_data = standard_scaler.fit_transform(data_outliers)

# Apply RobustScaler
robust_scaler = RobustScaler()
robust_data = robust_scaler.fit_transform(data_outliers)

# Display comparison
standard_df = pd.DataFrame(
    standard_data,
    columns=["age", "income"]
)

robust_df = pd.DataFrame(
    robust_data,
    columns=["age", "income"]
)

print("\nStandardScaler Output:")
print(standard_df.round(2))

print("\nRobustScaler Output:")
print(robust_df.round(2))

print("\nComparison:")
print("StandardScaler Mean:",
      standard_df.mean().round(2).values)

print("RobustScaler Median:",
      robust_df.median().round(2).values)

print("\nBONUS CHALLENGE COMPLETED")
