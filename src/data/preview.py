
def get_head(df, n=5):
    return df.head(n)


def get_tail(df, n=5):
    return df.tail(n)


def get_random_sample(df, n=5, random_state=42):
    n = min(n, len(df)) #for safety
    return df.sample(n=n, random_state=random_state)
