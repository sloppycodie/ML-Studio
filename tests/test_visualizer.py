import os
from dotenv import load_dotenv

from src.data.processor import process_dataset
from src.data.visualizer import (
    create_histogram,
    create_boxplot,
    create_correlation_heatmap,
    create_scatterplot
)

load_dotenv()

file_path = os.getenv("TEST_DATASET_PATH")

report = process_dataset(file_path)
df = report["dataframe"]

# Select numerical columns
numerical_columns = df.select_dtypes(include="number").columns.tolist()

# Test histogram
fig1 = create_histogram(df, numerical_columns[0])
print("Histogram:", type(fig1))

# Test boxplot
fig2 = create_boxplot(df, numerical_columns[0])
print("Boxplot:", type(fig2))

# Test correlation heatmap
fig3 = create_correlation_heatmap(df)
print("Heatmap:", type(fig3))

# Test scatterplot
if len(numerical_columns) >= 2:
    fig4 = create_scatterplot(
        df,
        numerical_columns[0],
        numerical_columns[1]
    )
    print("Scatterplot:", type(fig4))

print("\nAll visualization tests completed!")