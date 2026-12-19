import pandas as pd

from src.preprocessing.duplicates import remove_duplicates


df = pd.DataFrame({
    "Name": ["Rahim", "Karim", "Rahim", "Sadia", "Karim"],
    "Age": [25, 30, 25, 22, 30],
    "Salary": [30000, 40000, 30000, 25000, 40000]
})

print("Original Dataset:")
print(df)

# Keep first occurrence
result_first, report_first = remove_duplicates(df, keep="first")

print("\nKeep First:")
print(result_first)
print(report_first)

# Keep last occurrence
result_last, report_last = remove_duplicates(df, keep="last")

print("\nKeep Last:")
print(result_last)
print(report_last)

# Remove all duplicated occurrences
result_false, report_false = remove_duplicates(df, keep=False)

print("\nKeep False:")
print(result_false)
print(report_false)