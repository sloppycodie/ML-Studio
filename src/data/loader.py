import csv
import io

import pandas as pd


def detect_separator(text):
    """Return ',' or ';', whichever splits the header into more columns."""
    text = text.lstrip("\r\n")

    def column_count(sep):
        return len(next(csv.reader(io.StringIO(text), delimiter=sep), []))

    return max((",", ";"), key=column_count)


def load_csv(file):
    try:
        # Accept both a file path and an uploaded file object
        if hasattr(file, "read"):
            file.seek(0)
            content = file.read()
        else:
            with open(file, "rb") as f:
                content = f.read()

        if isinstance(content, bytes):
            content = content.decode("utf-8-sig")

        sep = detect_separator(content)
        return pd.read_csv(io.StringIO(content), sep=sep)

    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded CSV file is empty.")

    except pd.errors.ParserError:
        raise ValueError("Unable to parse CSV. Check the file format.")

    except Exception as e:
        raise ValueError(f"Error loading dataset: {e}")
