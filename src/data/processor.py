
from src.data.loader import load_csv
from src.data.analyzer import (
    get_dataset_shape,
    get_column_info,
    get_missing_values,
    get_duplicate_count,
    get_numerical_stats,
    get_categorical_stats
)
from src.data.preview import (
    get_head,
    get_tail,
    get_random_sample
)
from src.data.validation import (
    validate_not_empty,
    get_empty_columns,
    get_duplicate_columns,
    get_numerical_columns,
    get_categorical_columns,
    get_memory_usage
)
from src.core.session_state import set_dataset


def process_dataset(file):
    df = load_csv(file)

    validate_not_empty(df)

    dataset_name = getattr(file, "name", "Uploaded dataset")
    set_dataset(df, dataset_name)

    report = {
        "dataframe": df,
        "shape": get_dataset_shape(df),
        "column_info": get_column_info(df),
        "missing_values": get_missing_values(df),
        "duplicate_rows": get_duplicate_count(df),
        "numerical_stats": get_numerical_stats(df),
        "categorical_stats": get_categorical_stats(df),
        "head": get_head(df),
        "tail": get_tail(df),
        "random_sample": get_random_sample(df),
        "empty_columns": get_empty_columns(df),
        "duplicate_columns": get_duplicate_columns(df),
        "numerical_columns": get_numerical_columns(df),
        "categorical_columns": get_categorical_columns(df),
        "memory_usage": get_memory_usage(df)
    }

    return report