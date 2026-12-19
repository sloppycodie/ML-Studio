from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def build_column_transformer(transformers, remainder="drop"):
    return ColumnTransformer(
        transformers=transformers,
        remainder=remainder
    )