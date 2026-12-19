import os
from dotenv import load_dotenv
from src.data.loader import load_csv
from src.data.analyzer import (
    get_dataset_shape,
    get_column_info,
    get_missing_values,
    get_duplicate_count,
    get_numerical_stats,
    get_categorical_stats
)

load_dotenv()

dataset_path = os.getenv("TEST_DATASET_PATH")

if not dataset_path:
    raise ValueError("TEST_DATASET_PATH is not configured in .env")

df = load_csv(dataset_path)

print("SHAPE:")
print(get_dataset_shape(df))

print("\nCOLUMN INFO:")
print(get_column_info(df))

print("\nMISSING VALUES:")
print(get_missing_values(df))

print("\nDUPLICATES:")
print(get_duplicate_count(df))

print("\nNUMERICAL STATISTICS:")
print(get_numerical_stats(df))

print("\nCATEGORICAL STATISTICS:")
print(get_categorical_stats(df))
