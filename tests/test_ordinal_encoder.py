import pandas as pd

from src.preprocessing.ordinal_encoder import ordinal_encode


df = pd.DataFrame({
    "Education": [
        "Bachelor's",
        "High School",
        "PhD",
        "Master's",
        "Bachelor's"
    ],
    "Age": [22, 19, 35, 28, 24]
})

print("Original Dataset:")
print(df)

result = ordinal_encode(
    df,
    columns=["Education"],
    categories=[
        ["High School", "Bachelor's", "Master's", "PhD"]
    ]
)

print("\nEncoded Dataset:")
print(result)

print("\nOriginal Dataset Unchanged:")
print(df)