
import pandas as pd
from sklearn.impute import SimpleImputer


def impute_missing_values(
    df,
    numerical_strategy="mean",
    categorical_strategy="most_frequent",
    numerical_fill_value=0,
    categorical_fill_value="Unknown"
):
    df = df.copy()

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns

    # Numerical imputation
    if len(numerical_columns) > 0:
        numerical_imputer = SimpleImputer(
            strategy=numerical_strategy,
            fill_value=numerical_fill_value
        )

        df[numerical_columns] = numerical_imputer.fit_transform(
            df[numerical_columns]
        )

    # Categorical imputation
    if len(categorical_columns) > 0:
        categorical_imputer = SimpleImputer(
            strategy=categorical_strategy,
            fill_value=categorical_fill_value
        )

        df[categorical_columns] = categorical_imputer.fit_transform(
            df[categorical_columns]
        )

    return df
