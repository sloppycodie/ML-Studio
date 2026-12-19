import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def standard_scale(df, columns):
    df = df.copy()

    scaler = StandardScaler()

    df[columns] = scaler.fit_transform(df[columns])

    return df


def minmax_scale(df, columns, feature_range=(0, 1)):
    df = df.copy()

    scaler = MinMaxScaler(feature_range=feature_range)

    df[columns] = scaler.fit_transform(df[columns])

    return df