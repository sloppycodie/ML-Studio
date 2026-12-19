import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def one_hot_encode(df, columns):
    df = df.copy()

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    encoded_array = encoder.fit_transform(df[columns])

    encoded_columns = encoder.get_feature_names_out(columns)

    encoded_df = pd.DataFrame(
        encoded_array,
        columns=encoded_columns,
        index=df.index
    )

    df = df.drop(columns=columns)

    df = pd.concat([df, encoded_df], axis=1)

    return df