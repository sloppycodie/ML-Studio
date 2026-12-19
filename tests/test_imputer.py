import pandas as pd

from src.preprocessing.imputer import impute_missing_values


df = pd.DataFrame({
    "Age": [20, 25, None, 35, 40],
    "Salary": [20000, None, 30000, 40000, 50000],
    "City": ["Dhaka", None, "Khulna", "Dhaka", "Sylhet"]
})

print("Original Dataset:")
print(df)

# Mean + Most Frequent
result1 = impute_missing_values(
    df,
    numerical_strategy="mean",
    categorical_strategy="most_frequent"
)

print("\nMean + Most Frequent:")
print(result1)

# Median + Constant
result2 = impute_missing_values(
    df,
    numerical_strategy="median",
    categorical_strategy="constant"
)

print("\nMedian + Constant:")
print(result2)

print("\nAll tests completed!")

custom_result = impute_missing_values(
    df,
    numerical_strategy="constant",
    categorical_strategy="constant",
    numerical_fill_value=-1,
    categorical_fill_value="Not Provided"
)

print(custom_result)
print(custom_result.isnull().sum())