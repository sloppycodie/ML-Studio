from src.data.processor import process_dataset
from src.data.exporter import export_analysis_report
from dotenv import load_dotenv
import os

load_dotenv()

file_path = os.getenv("TEST_DATASET_PATH")

report = process_dataset(file_path)

exported_report = export_analysis_report(report)

print(exported_report)
print("\nExport successful!")