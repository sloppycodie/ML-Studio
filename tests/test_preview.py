import os
from dotenv import load_dotenv
from src.data.loader import load_csv
from src.data.preview import (
    get_head,
    get_tail,
    get_random_sample)


load_dotenv()

dataset_path = os.getenv("TEST_DATASET_PATH")

if not dataset_path:
    raise ValueError("TEST_DATASET_PATH is not configured in .env")

df = load_csv(dataset_path)

print("FIRST 5 ROWS:")
print(get_head(df))

print("\nLAST 5 ROWS:")
print(get_tail(df))

print("\nRANDOM SAMPLE:")
print(get_random_sample(df))
