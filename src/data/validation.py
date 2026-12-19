def validate_not_empty(df):
    if df.empty:
        raise ValueError("Dataset is empty. Please upload a valid dataset.")
    return True

def get_empty_columns(df):
    return df.columns[df.isnull().all()].tolist()

def get_duplicate_columns(df):
    return df.columns[df.columns.duplicated()].tolist()


def get_numerical_columns(df):
    return df.select_dtypes(include="number").columns.tolist()


def get_categorical_columns(df):
    return df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

#Return total DataFrame memory usage in MB.
def get_memory_usage(df):
    memory_bytes = df.memory_usage(deep=True).sum()
    memory_mb = memory_bytes / (1024 ** 2)

    return round(memory_mb, 4)
