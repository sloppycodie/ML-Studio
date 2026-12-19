import pandas as pd

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from src.preprocessing.pipeline_builder import build_pipeline


df = pd.DataFrame({
    "Age": [20, 25, 30, 35, 40, 45, 50, 55],
    "City": [
        "Dhaka", "Sylhet", "Khulna", "Dhaka",
        "Rajshahi", "Sylhet", "Dhaka", "Khulna"
    ]
})

y = [20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000]

X_train, X_test, y_train, y_test = train_test_split(
    df, y, test_size=0.25, random_state=42
)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), ["Age"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["City"])
])

pipeline = build_pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)

print("Actual:", y_test)
print("Predictions:", predictions)
print("Test R2 Score:", pipeline.score(X_test, y_test))