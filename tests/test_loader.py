import os
from dotenv import load_dotenv
from src.data.loader import load_csv

load_dotenv()

dataset_path = os.getenv("TEST_DATASET_PATH")

if not dataset_path:
    raise ValueError("TEST_DATASET_PATH is not configured in .env")

df = load_csv(dataset_path)

print(df.shape)
print(df.describe())