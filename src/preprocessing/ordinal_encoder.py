import pandas as pd
from sklearn.preprocessing import OrdinalEncoder


def ordinal_encode(df, columns, categories):
    df = df.copy()

    encoder = OrdinalEncoder(
        categories=categories,
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    df[columns] = encoder.fit_transform(df[columns])

    return df