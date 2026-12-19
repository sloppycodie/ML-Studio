import pandas as pd

from src.preprocessing.scaler import standard_scale, minmax_scale


df = pd.DataFrame({
    "Age": [20, 25, 30, 35, 40],
    "Salary": [20000, 30000, 40000, 50000, 60000],
    "City": ["Dhaka", "Sylhet", "Khulna", "Dhaka", "Rajshahi"]
})

print("Original Dataset:")
print(df)

# Standard Scaling
standard_result = standard_scale(
    df,
    columns=["Age", "Salary"]
)

print("\nStandard Scaled Dataset:")
print(standard_result)

# Min-Max Scaling
minmax_result = minmax_scale(
    df,
    columns=["Age", "Salary"]
)

print("\nMin-Max Scaled Dataset:")
print(minmax_result)

print("\nOriginal Dataset Unchanged:")
print(df)