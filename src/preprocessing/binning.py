import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer


def apply_binning(df, columns, n_bins=5, strategy="quantile"):
    df = df.copy()

    binning = KBinsDiscretizer(
        n_bins=n_bins,
        encode="ordinal",
        strategy=strategy
    )

    df[columns] = binning.fit_transform(df[columns])

    return df