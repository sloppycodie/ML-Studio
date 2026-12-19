import pandas as pd

from src.preprocessing.binning import apply_binning


df = pd.DataFrame({
    "Age": [18, 22, 25, 30, 35, 40, 45, 50, 60, 70],
    "Salary": [15000, 18000, 22000, 25000, 30000, 40000, 50000, 70000, 100000, 200000],
    "Experience": [0, 1, 2, 3, 5, 7, 10, 12, 15, 20]
})

print("Original Dataset:")
print(df)

# Equal-width binning
uniform_result = apply_binning(
    df,
    columns=["Age", "Salary"],
    n_bins=4,
    strategy="uniform"
)

print("\nEqual-width Binning:")
print(uniform_result)

# Equal-frequency binning
quantile_result = apply_binning(
    df,
    columns=["Age", "Salary"],
    n_bins=4,
    strategy="quantile"
)

print("\nEqual-frequency Binning:")
print(quantile_result)

print("\nOriginal Dataset Unchanged:")
print(df)