
import pandas as pd


def load_csv(file):
    try:
        df = pd.read_csv(file)
        return df

    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded CSV file is empty.")

    except pd.errors.ParserError:
        raise ValueError("Unable to parse CSV. Check the file format.")

    except Exception as e:
        raise ValueError(f"Error loading dataset: {e}")
