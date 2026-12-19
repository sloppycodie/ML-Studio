import pandas as pd


def export_analysis_report(report):
    column_info = report["column_info"].copy()
    missing_values = report["missing_values"].copy()

    column_info = column_info.set_index("Column")

    combined_report = column_info.join(missing_values)

    return combined_report