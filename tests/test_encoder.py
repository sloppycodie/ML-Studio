import pandas as pd

from src.preprocessing.encoder import one_hot_encode


df = pd.DataFrame({
    "Age": [20, 25, 30, 35],
    "City": ["Dhaka", "Sylhet", "Dhaka", "Khulna"],
    "Gender": ["Male", "Female", "Male", "Female"],
    "Salary": [20000, 30000, 40000, 50000]
})

print("Original Dataset:")
print(df)

result = one_hot_encode(df, ["City"])

print("\nEncoded Dataset:")
print(result)

print("\nOriginal columns:", df.columns.tolist())
print("New columns:", result.columns.tolist())