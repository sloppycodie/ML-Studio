import pandas as pd
from sklearn.preprocessing import PowerTransformer


def apply_power_transformer(df, columns, method="yeo-johnson", standardize=True):
    df = df.copy()

    transformer = PowerTransformer(
        method=method,
        standardize=standardize
    )

    df[columns] = transformer.fit_transform(df[columns])

    return df