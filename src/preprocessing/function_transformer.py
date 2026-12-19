import pandas as pd
import numpy as np
from sklearn.preprocessing import FunctionTransformer


def apply_function_transformer(df, columns, function="log1p"):
    df = df.copy()

    transformations = {
        "log1p": np.log1p,
        "sqrt": np.sqrt,
        "square": np.square,
        "reciprocal": lambda x: 1 / x
    }

    if function not in transformations:
        raise ValueError(f"Unsupported transformation: {function}")

    transformer = FunctionTransformer(
        transformations[function],
        validate=True
    )

    df[columns] = transformer.transform(df[columns])

    return df