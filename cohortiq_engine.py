"""CohortIQ: faithful implementation of the supplied Cohort Analysis notebook.

The engine intentionally keeps the notebook's all-country scope, cleaning order,
monthly first-purchase cohorts, unobserved-period NaNs, percentile RFM scoring,
rule-based segments, and log1p/standardized K-Means model selection.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score

REQUIRED_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID"]
SERVICE_DESCRIPTIONS = {"manual", "discount", "postage", "cruk commission", "dotcom postage"}

class CohortIQError(ValueError):
    """Raised when uploaded data cannot support the original CohortIQ analysis."""

def normalize_columns(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = df.columns.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    return df

def preprocess_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = normalize_columns(raw)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise CohortIQError(f"Missing required columns: {', '.join(missing)}")
    original_rows = len(df)
    df = df.rename(columns={"Customer ID": "CustomerID", "Price": "UnitPrice"})
    required = ["Invoice", "StockCode", "Quantity", "UnitPrice", "InvoiceDate", "CustomerID"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    log = []
    def record(step, before):
        log.append({"step": step, "rows_before": int(before), "rows_after": int(len(df)), "rows_removed": int(before-len(df))})
    before = len(df)
    df = df.dropna(subset=required).copy(); record("Missing required values", before)
    before = len(df)
    df = df.drop_duplicates().copy(); record("Exact duplicate rows", before)
    before = len(df)
    df = df[df["Quantity"] > 0].copy(); record("Non-positive quantities", before)
    before = len(df)
    df = df[df["UnitPrice"] >= 0].copy(); record("Negative unit prices", before)
    before = len(df)
    desc = df["Description"].astype("string").str.strip().str.casefold()
    df = df[~desc.isin(SERVICE_DESCRIPTIONS)].copy(); record("Known service/non-product lines", before)
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    df = df.reset_index(drop=True)
    if df.empty:
        raise CohortIQError("No transactions remain after the original CohortIQ cleaning steps.")
    if df["CustomerID"].nunique() < 3:
        raise CohortIQError("At least three customers are required for cohort and RFM analysis.")
    report = pd.DataFrame(log)
    audit = {
        "original_rows": int(original_rows), "retained_rows": int(len(df)),
        "rows_removed": int(original_rows-len(df)),
        "duplicate_rows_observed": int(raw.duplicated().sum()),
        "unique_customers": int(df["CustomerID"].nunique()),
        "unique_invoices": int(df["Invoice"].nunique()),
        "zero_price_lines_retained": int(df["UnitPrice"].eq(0).sum()),
        "date_min": str(df["InvoiceDate"].min()), "date_max": str(df["InvoiceDate"].max()),
        "total_revenue": float(df["Revenue"].sum()),
    }
    return df, report, audit

def build_cohort_matrices(tx: pd.DataFrame) -> dict:
    df = tx.copy()
    df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M")
    first = df.groupby("CustomerID", observed=True)["InvoiceMonth"].min().rename("CohortMonth")
    df = df.drop(columns=["CohortMonth"], errors="ignore").join(first, on="CustomerID")
    df["CohortIndex"] = ((df["InvoiceMonth"].dt.year-df["CohortMonth"].dt.year)*12 + df["InvoiceMonth"].dt.month-df["CohortMonth"].dt.month)
    if df["CohortMonth"].isna().any() or df["CohortIndex"].lt(0).any():
        raise CohortIQError("Cohort assignment validation failed.")
    counts = (df.groupby(["CohortMonth","CohortIndex"], observed=True)["CustomerID"].nunique().rename("CustomerCount").reset_index())
    customer_pivot = counts.pivot(index="CohortMonth", columns="CohortIndex", values="CustomerCount").sort_index()
    if 0 not in customer_pivot.columns or customer_pivot[0].isna().any() or customer_pivot[0].le(0).any():
        raise CohortIQError("Month-zero cohort sizes are missing or invalid.")
    retention = customer_pivot.div(customer_pivot[0], axis=0)*100
    if (retention.drop(columns=0).stack() > 100).any():
        raise CohortIQError("Retention exceeds 100%; inspect cohort assignment and input records.")
    perf = (df.groupby(["CohortMonth","CohortIndex"], observed=True)
            .agg(ActiveCustomers=("CustomerID","nunique"), TotalRevenue=("Revenue","sum"), TotalOrders=("Invoice","nunique"))
            .reset_index())
    revenue = perf.pivot(index="CohortMonth", columns="CohortIndex", values="TotalRevenue").sort_index()
    active = perf.pivot(index="CohortMonth", columns="CohortIndex", values="ActiveCustomers").sort_index()
    orders = perf.pivot(index="CohortMonth", columns="CohortIndex", values="TotalOrders").sort_index()
    rpc = revenue.divide(active.where(active > 0))
    return {"transactions": df, "retention": retention, "revenue": revenue, "active_customers": active,
            "orders": orders, "revenue_per_active_customer": rpc, "cohort_performance": perf,
            "cohort_sizes": customer_pivot[0].rename("CohortSize").reset_index()}

def build_rfm(tx: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    ref = tx["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (tx.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (ref-x.max()).days),
        Frequency=("Invoice","nunique"), Monetary=("Revenue","sum"),
        FirstPurchase=("InvoiceDate","min"), LastPurchase=("InvoiceDate","max"))
        .reset_index())
    if rfm.empty or rfm[["Recency","Frequency","Monetary"]].isna().any().any():
        raise CohortIQError("RFM metrics could not be calculated for this data.")
    if (rfm["Recency"] < 0).any() or (rfm["Frequency"] <= 0).any() or (rfm["Monetary"] < 0).any():
        raise CohortIQError("Invalid RFM values detected.")
    rfm["R_Score"] = (4-np.floor(rfm["Recency"].rank(pct=True, method="average")*4)).clip(1,4).astype(int)
    rfm["F_Score"] = np.ceil(rfm["Frequency"].rank(pct=True, method="average")*4).clip(1,4).astype(int)
    rfm["M_Score"] = np.ceil(rfm["Monetary"].rank(pct=True, method="average")*4).clip(1,4).astype(int)
    rfm["RFM_Score"] = rfm[["R_Score","F_Score","M_Score"]].sum(axis=1)
    def segment(row):
        r,f,m = row["R_Score"],row["F_Score"],row["M_Score"]
        if r>=3 and f>=3 and m>=3: return "Champions"
        elif r>=3 and f>=2: return "Loyal Customers"
        elif r>=3 and f<=2: return "Recent Customers"
        elif r<=2 and f>=3 and m>=3: return "At Risk - High Value"
        elif r<=2 and f>=3: return "At Risk - Loyal"
        elif r<=2 and f<=2: return "Needs Attention"
        return "Potential Loyalists"  # retained as in notebook, though prior rules cover all score combinations
    rfm["RFM_Segment"] = rfm.apply(segment, axis=1)
    summary = (rfm.groupby("RFM_Segment").agg(
        Customers=("CustomerID","nunique"), AvgRecency=("Recency","mean"), MedianRecency=("Recency","median"),
        AvgFrequency=("Frequency","mean"), MedianFrequency=("Frequency","median"),
        AvgMonetary=("Monetary","mean"), MedianMonetary=("Monetary","median"), TotalRevenue=("Monetary","sum")))
    total_c,total_r = summary["Customers"].sum(),summary["TotalRevenue"].sum()
    summary["CustomerSharePct"] = summary["Customers"]/total_c*100
    summary["RevenueSharePct"] = summary["TotalRevenue"]/total_r*100 if total_r else np.nan
    summary["RevenuePerCustomer"] = summary["TotalRevenue"]/summary["Customers"]
    summary = summary.sort_values("TotalRevenue",ascending=False).round(2)
    # Preserve the notebook's candidate K range, transform, scaler and selection by maximum silhouette.
    features = rfm[["Recency","Frequency","Monetary"]].copy()
    if features.isna().any().any() or (features < 0).any().any() or len(rfm) < 4:
        raise CohortIQError("Insufficient valid RFM rows for clustering.")
    scaled = StandardScaler().fit_transform(np.log1p(features))
    max_k = min(8,len(rfm)-1)
    evaluations=[]
    for k in range(2,max_k+1):
        model=KMeans(n_clusters=k,n_init=20,random_state=42)
        labels=model.fit_predict(scaled)
        evaluations.append({"K":k,"Inertia":float(model.inertia_),
            "SilhouetteScore":float(silhouette_score(scaled,labels)),
            "DaviesBouldinScore":float(davies_bouldin_score(scaled,labels)),
            "SmallestCluster":int(pd.Series(labels).value_counts().min())})
    evaluation=pd.DataFrame(evaluations)
    best_k=int(evaluation.loc[evaluation["SilhouetteScore"].idxmax(),"K"])
    final=KMeans(n_clusters=best_k,n_init=20,random_state=42)
    rfm["Cluster"]=final.fit_predict(scaled)
    cluster_summary=(rfm.groupby("Cluster").agg(
        Customers=("CustomerID","nunique"),AvgRecency=("Recency","mean"),MedianRecency=("Recency","median"),
        AvgFrequency=("Frequency","mean"),MedianFrequency=("Frequency","median"),
        AvgMonetary=("Monetary","mean"),MedianMonetary=("Monetary","median"),TotalRevenue=("Monetary","sum")))
    cluster_summary["CustomerSharePct"] = cluster_summary["Customers"]/len(rfm)*100
    cluster_summary["RevenueSharePct"] = cluster_summary["TotalRevenue"]/rfm["Monetary"].sum()*100 if rfm["Monetary"].sum() else np.nan
    cluster_summary=cluster_summary.round(2)
    meta={"reference_date":str(ref),"customers":int(len(rfm)),"selected_k":best_k,
          "selected_silhouette":float(evaluation.loc[evaluation.K.eq(best_k),"SilhouetteScore"].iloc[0]),
          "segment_count":int(rfm["RFM_Segment"].nunique())}
    return rfm,summary,evaluation, {"cluster_summary":cluster_summary,"metadata":meta}

def run_cohortiq(raw: pd.DataFrame) -> dict:
    tx,cleaning_report,audit=preprocess_transactions(raw)
    matrices=build_cohort_matrices(tx)
    rfm,segment_summary,evaluation,cluster=build_rfm(tx)
    return {"transactions":tx,"cleaning_report":cleaning_report,"audit":audit,**matrices,
            "rfm":rfm,"segment_summary":segment_summary,"model_evaluation":evaluation,
            "cluster_summary":cluster["cluster_summary"],"metadata":cluster["metadata"]}
