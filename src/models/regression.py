
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    PolynomialFeatures
)

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def train_regression_model(
    df,
    target_column,
    model_type="Linear Regression",
    test_size=0.2,
    random_state=42,
    alpha=1.0,
    degree=2,
    preprocessing_pipeline=None
):

    df = df.copy()

    # Validate dataset
    if target_column not in df.columns:
        raise ValueError("Target column does not exist.")

    if len(df) < 5:
        raise ValueError("At least 5 rows are required.")

    # Separate target and features
    y = pd.to_numeric(df[target_column], errors="coerce")

    valid_rows = y.notna()

    X = df.loc[valid_rows].drop(columns=[target_column])
    y = y.loc[valid_rows]

    if len(y) < 5:
        raise ValueError(
            "Not enough rows with valid numerical target values."
        )

    X = X.dropna(axis=1, how="all")

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns found.")

    if not 0 < test_size < 1:
        raise ValueError("Test size must be between 0 and 1.")

    # Select algorithm
    if model_type == "Linear Regression":
        estimator = LinearRegression()

    elif model_type == "Polynomial Regression":
        if degree < 2:
            raise ValueError("Polynomial degree must be at least 2.")

        estimator = LinearRegression()

    elif model_type == "Ridge Regression":
        if alpha < 0:
            raise ValueError("Alpha cannot be negative.")

        estimator = Ridge(alpha=alpha)

    elif model_type == "Lasso Regression":
        if alpha < 0:
            raise ValueError("Alpha cannot be negative.")

        estimator = Lasso(
            alpha=alpha,
            max_iter=10000
        )

    else:
        raise ValueError("Unsupported regression model.")

    # Split BEFORE fitting any preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    if preprocessing_pipeline is not None:

        preprocessor = clone(preprocessing_pipeline)

        if model_type == "Polynomial Regression":

            preprocessor = Pipeline(
                steps=[
                    ("preprocessing", preprocessor),
                    (
                        "polynomial",
                        PolynomialFeatures(
                            degree=degree,
                            include_bias=False
                        )
                    ),
                    ("scaler", StandardScaler())
                ]
            )
    else:

        # Automatic preprocessing
        numerical_columns = X.select_dtypes(
            include="number"
        ).columns.tolist()

        categorical_columns = X.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns.tolist()

        if not numerical_columns and not categorical_columns:
            raise ValueError(
                "No supported numerical or categorical features found."
            )

        transformers = []

        if numerical_columns:

            numerical_steps = [
                ("imputer", SimpleImputer(strategy="median"))
            ]

            if model_type == "Polynomial Regression":

                numerical_steps.append(
                    (
                        "polynomial",
                        PolynomialFeatures(
                            degree=degree,
                            include_bias=False
                        )
                    )
                )

            numerical_steps.append(
                ("scaler", StandardScaler())
            )

            numerical_pipeline = Pipeline(
                steps=numerical_steps
            )

            transformers.append(
                (
                    "numerical",
                    numerical_pipeline,
                    numerical_columns
                )
            )

        if categorical_columns:

            categorical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False
                        )
                    )
                ]
            )

            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    categorical_columns
                )
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

    # Complete training pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator)
        ]
    )

    # Fit only on training data
    pipeline.fit(X_train, y_train)

    # Predict on test data
    predictions = pipeline.predict(X_test)

    # Evaluation metrics
    metrics = {
        "MAE": mean_absolute_error(
            y_test,
            predictions
        ),
        "RMSE": mean_squared_error(
            y_test,
            predictions
        ) ** 0.5,
        "R2 Score": r2_score(
            y_test,
            predictions
        )
    }

    # Prediction results
    predictions_df = pd.DataFrame(
        {
            "Actual": y_test.to_numpy(),
            "Predicted": predictions,
            "Residual": y_test.to_numpy() - predictions
        },
        index=y_test.index
    )

    return {
        "model": pipeline,
        "metrics": metrics,
        "predictions": predictions_df,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "feature_count": X.shape[1],
        "target_column": target_column,
        "model_type": model_type,
        "test_size": test_size,
        "random_state": random_state,
        "alpha": alpha,
        "degree": degree,
        "preprocessing_method": (
            "Pipeline Builder"
            if preprocessing_pipeline is not None
            else "Automatic Preprocessing"
        )
    }
