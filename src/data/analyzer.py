import pandas as pd

#For rows and columns
def get_dataset_shape(df):
    return{
        "rows" : df.shape[0],
        "columns" : df.shape[1]
    }

#For column info
def get_column_info(df):
    return pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Count": df.notna().sum().values
    })

#For null count
def get_missing_values(df):
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (df.isnull().mean() * 100).round(2)
    })

    return missing.sort_values(
        by="Missing Count",
        ascending=False
    )

#for duplicate rows
def get_duplicate_count(df):
    return int(df.duplicated().sum())

#describe
def get_numerical_stats(df):
    return df.describe()


def get_categorical_stats(df):
    categorical = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    if categorical.shape[1] == 0:
        return pd.DataFrame()

    return categorical.describe()

def get_column_summary(df, column):
    series = df[column]

    return {
        "column": column,
        "data_type": str(series.dtype),
        "missing_values": int(series.isnull().sum()),
        "unique_values": int(series.nunique()),
        "total_values": len(series)
    }