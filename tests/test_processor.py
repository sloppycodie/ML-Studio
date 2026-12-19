
import os
from dotenv import load_dotenv

from src.data.processor import process_dataset

load_dotenv()

dataset_path = os.getenv("TEST_DATASET_PATH")

if not dataset_path:
    raise ValueError("Dataset path missing in .env")

report = process_dataset(dataset_path)

print("SHAPE:", report["shape"])
print("\nCOLUMN INFO:")
print(report["column_info"])

print("\nMISSING VALUES:")
print(report["missing_values"])

print("\nDUPLICATE ROWS:", report["duplicate_rows"])
print("\nNUMERICAL COLUMNS:", report["numerical_columns"])
print("\nCATEGORICAL COLUMNS:", report["categorical_columns"])
print("\nEMPTY COLUMNS:", report["empty_columns"])
print("\nDUPLICATE COLUMNS:", report["duplicate_columns"])
print("\nMEMORY USAGE:", report["memory_usage"], "MB")
