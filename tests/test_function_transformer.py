import pandas as pd

from src.preprocessing.function_transformer import apply_function_transformer


df = pd.DataFrame({
    "Log_Data": [1, 2, 5, 10, 20],
    "Sqrt_Data": [4, 9, 16, 25, 36],
    "Square_Data": [2, 3, 4, 5, 6],
    "Reciprocal_Data": [1, 2, 4, 5, 10]
})

print("Original Dataset:")
print(df)

# Log transformation
log_result = apply_function_transformer(
    df, ["Log_Data"], function="log1p"
)
print("\nLog Transformation:")
print(log_result)

# Square root transformation
sqrt_result = apply_function_transformer(
    df, ["Sqrt_Data"], function="sqrt"
)
print("\nSquare Root Transformation:")
print(sqrt_result)

# Square transformation
square_result = apply_function_transformer(
    df, ["Square_Data"], function="square"
)
print("\nSquare Transformation:")
print(square_result)

# Reciprocal transformation
reciprocal_result = apply_function_transformer(
    df, ["Reciprocal_Data"], function="reciprocal"
)
print("\nReciprocal Transformation:")
print(reciprocal_result)

print("\nOriginal Dataset Unchanged:")
print(df)
