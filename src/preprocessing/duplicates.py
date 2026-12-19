def remove_duplicates(df, keep="first"):
    df = df.copy()

    duplicate_count = df.duplicated().sum()

    cleaned_df = df.drop_duplicates(keep=keep)

    removed_count = len(df) - len(cleaned_df)

    return cleaned_df, {
        "original_rows": len(df),
        "duplicate_rows": int(duplicate_count),
        "removed_rows": removed_count,
        "remaining_rows": len(cleaned_df)
    }