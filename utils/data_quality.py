import pandas as pd
from engines.valuepilot_engine import REQUIRED_COLUMNS

def inspect_upload(df: pd.DataFrame) -> dict:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    report = {"rows": len(df), "columns": len(df.columns), "missing_required_columns": missing,
              "duplicate_rows": int(df.duplicated().sum()), "missing_customer_ids": int(df["Customer ID"].isna().sum()) if "Customer ID" in df else None,
              "invalid_dates": int(pd.to_datetime(df["InvoiceDate"], errors="coerce").isna().sum()) if "InvoiceDate" in df else None,
              "invalid_quantity": int(pd.to_numeric(df["Quantity"], errors="coerce").isna().sum()) if "Quantity" in df else None,
              "invalid_price": int(pd.to_numeric(df["Price"], errors="coerce").isna().sum()) if "Price" in df else None}
    if "Country" in df: report["country_values"] = int(df["Country"].nunique(dropna=True))
    if "InvoiceDate" in df:
        dates = pd.to_datetime(df["InvoiceDate"], errors="coerce").dropna()
        report["date_min"] = str(dates.min()) if len(dates) else None
        report["date_max"] = str(dates.max()) if len(dates) else None
    return report
