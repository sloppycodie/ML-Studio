import pandas as pd

from src.preprocessing.power_transformer import apply_power_transformer


df = pd.DataFrame({
    "Salary": [20000, 25000, 30000, 50000, 100000, 250000],
    "Age": [20, 25, 30, 35, 40, 50],
    "Profit": [-100, 0, 50, 100, 500, 2000]
})

print("Original Dataset:")
print(df)

# Yeo-Johnson: supports negative values
yeo_result = apply_power_transformer(
    df,
    columns=["Salary", "Profit"],
    method="yeo-johnson"
)

print("\nYeo-Johnson Result:")
print(yeo_result)

# Box-Cox: strictly positive values only
boxcox_result = apply_power_transformer(
    df,
    columns=["Salary", "Age"],
    method="box-cox"
)

print("\nBox-Cox Result:")
print(boxcox_result)

print("\nOriginal Dataset Unchanged:")
print(df)
