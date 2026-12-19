
import pandas as pd

from src.data.validation import (validate_not_empty, 
                                get_empty_columns,
                                get_duplicate_columns,
                                get_numerical_columns,
                                get_categorical_columns,
                                get_memory_usage)

df = pd.DataFrame({
    "Age": [20, 25, 30],
    "Salary": [20000, 30000, 40000],
    "Department": [None, None, None]
})

print(validate_not_empty(df))

empty_df = pd.DataFrame()

try:
    validate_not_empty(empty_df)
except ValueError as e:
    print("Expected error:", e)

print("Empty columns:", get_empty_columns(df))

duplicate_df = pd.DataFrame(
    [[20, 50000, 25]],
    columns=["Age", "Salary", "Age"]
)

print("Duplicate columns:", get_duplicate_columns(duplicate_df))

df = pd.DataFrame({
    "Age": [20, 25, 30],
    "Salary": [20000.0, 30000.0, 40000.0],
    "Gender": ["M", "F", "M"],
    "Is_Student": [True, False, True]
})

print("Numerical:", get_numerical_columns(df))
print("Categorical:", get_categorical_columns(df))
print("Memory usage:", get_memory_usage(df), "MB")