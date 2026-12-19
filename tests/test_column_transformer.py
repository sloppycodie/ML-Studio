import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler

from src.preprocessing.column_transformer import build_column_transformer


df = pd.DataFrame({
    "Age": [20, 25, 30, 35, 40],
    "Salary": [20000, 30000, 40000, 50000, 60000],
    "City": ["Dhaka", "Sylhet", "Khulna", "Dhaka", "Rajshahi"]
})

print("Original Dataset:")
print(df)

transformers = [
    ("age_scaling", StandardScaler(), ["Age"]),
    ("salary_scaling", MinMaxScaler(), ["Salary"]),
    ("city_encoding", OneHotEncoder(sparse_output=False), ["City"])
]

preprocessor = build_column_transformer(
    transformers=transformers,
    remainder="drop"
)

result = preprocessor.fit_transform(df)

print("\nTransformed Dataset:")
print(result)

print("\nOutput Shape:", result.shape)
print("\nOriginal Dataset Unchanged:")
print(df)