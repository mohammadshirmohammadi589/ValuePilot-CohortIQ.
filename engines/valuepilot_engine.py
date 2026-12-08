"""ValuePilot engine: faithful implementation of the supplied CLV notebook.

This module intentionally preserves the notebook's UK filter, transaction cleaning,
Mar-May 2010 feature window, Jun-Nov 2010 future outcome window, independent
4-cluster KMeans models, score bins, future-revenue 3-cluster target, and model
selection procedure. It does not calculate monetary lifetime value.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import gc
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.base import clone
from itertools import product
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score, confusion_matrix)

REQUIRED_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
FEATURE_COLUMNS = ["Recency", "Frequency", "Revenue", "RecencyCluster", "FrequencyCluster", "RevenueCluster", "OverallScore"]
TRAIN_START = pd.Timestamp("2010-03-01")
TRAIN_END = pd.Timestamp("2010-06-01")
TARGET_START = pd.Timestamp("2010-06-01")
TARGET_END = pd.Timestamp("2010-12-01")

class ValuePilotError(ValueError):
    pass

def order_cluster(cluster_col: str, target_col: str, data: pd.DataFrame, ascending: bool = True) -> pd.DataFrame:
    means = data.groupby(cluster_col)[target_col].mean()
    ordered = means.sort_values(ascending=ascending).index
    mapping = {old: new for new, old in enumerate(ordered)}
    result = data.copy()
    result[cluster_col] = result[cluster_col].map(mapping)
    return result

def preprocess_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    df = raw.copy()
    original_rows = len(df)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    audit = {"original_rows": original_rows, "missing_customer_id": int(df["Customer ID"].isna().sum()),
             "invalid_dates": int(df["InvoiceDate"].isna().sum()), "duplicate_rows_observed_not_removed": int(df.duplicated().sum())}
    before_drop = len(df)
    df = df.dropna(subset=["Customer ID", "InvoiceDate", "Invoice", "Quantity", "Price"]).copy()
    audit["rows_dropped_missing_required_values"] = before_drop - len(df)
    df["Customer ID"] = df["Customer ID"].astype("int64")
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["Country"] = df["Country"].astype("string").str.strip()
    df["IsCancelled"] = df["Invoice"].str.upper().str.startswith("C")
    df["Revenue"] = df["Quantity"] * df["Price"]
    audit["cancelled_invoice_rows"] = int(df["IsCancelled"].sum())
    audit["non_positive_quantity_rows"] = int((df["Quantity"] <= 0).sum())
    audit["non_positive_price_rows"] = int((df["Price"] <= 0).sum())
    audit["non_uk_rows"] = int((df["Country"] != "United Kingdom").sum())
    tx = df.loc[(df["Country"] == "United Kingdom") & (~df["IsCancelled"]) &
                (df["Quantity"] > 0) & (df["Price"] > 0)].copy().reset_index(drop=True)
    audit["retained_rows"] = len(tx)
    audit["unique_customers"] = int(tx["Customer ID"].nunique())
    audit["date_min"] = str(tx["InvoiceDate"].min()) if len(tx) else None
    audit["date_max"] = str(tx["InvoiceDate"].max()) if len(tx) else None
    audit["duplicate_rows_removed"] = 0
    return tx, audit

def build_historical_customer_value(tx: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    tx_3m = tx.loc[(tx["InvoiceDate"] >= TRAIN_START) & (tx["InvoiceDate"] < TRAIN_END)].copy()
    if tx_3m.empty:
        raise ValueError("No UK transactions found in the original feature window (2010-03-01 to 2010-06-01).")
    customer_ids = tx_3m["Customer ID"].drop_duplicates().sort_values()
    users = pd.DataFrame({"Customer ID": customer_ids.to_numpy()})
    snapshot = tx_3m["InvoiceDate"].max() + pd.Timedelta(days=1)
    last = tx_3m.groupby("Customer ID")["InvoiceDate"].max().rename("MaxPurchaseDate")
    users = users.merge(last, on="Customer ID", how="left", validate="one_to_one")
    users["Recency"] = (snapshot - users["MaxPurchaseDate"]).dt.days
    freq = tx_3m.groupby("Customer ID")["Invoice"].nunique().rename("Frequency")
    revenue = tx_3m.groupby("Customer ID")["Revenue"].sum().rename("Revenue")
    users = users.merge(freq, on="Customer ID", validate="one_to_one").merge(revenue, on="Customer ID", validate="one_to_one")
    if (users[["Recency", "Frequency", "Revenue"]].isna().any().any() or
        (users["Recency"] < 0).any() or (users["Frequency"] < 1).any() or
        (users["Revenue"] < 0).any() or not np.isfinite(users[["Recency", "Frequency", "Revenue"]]).all().all()):
        raise ValueError("Invalid customer-level features found; review input data.")
    cluster_specs = [("Recency", "RecencyCluster", False, False),
                     ("Frequency", "FrequencyCluster", True, False),
                     ("Revenue", "RevenueCluster", True, True)]
    for metric, cluster, ascending, log_transform in cluster_specs:
        if users[metric].nunique() < 4:
            raise ValueError(f"At least four unique {metric} values are required for the original 4-cluster methodology.")
        values = np.log1p(users[[metric]]) if log_transform else users[[metric]]
        km = KMeans(n_clusters=4, random_state=42, n_init=10)
        users[cluster] = km.fit_predict(values)
        users = order_cluster(cluster, metric, users, ascending=ascending)
    users["OverallScore"] = users[["RecencyCluster", "FrequencyCluster", "RevenueCluster"]].sum(axis=1)
    users["Segment"] = pd.cut(users["OverallScore"], bins=[-1, 3, 6, 9], labels=["Low-Value", "Mid-Value", "High-Value"])
    metadata = {"snapshot_date": str(snapshot), "feature_period_start": str(TRAIN_START.date()),
                "feature_period_end_exclusive": str(TRAIN_END.date()), "customers": len(users)}
    return users, metadata

def train_future_value_classifier(tx: pd.DataFrame, customers: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    tx_future = tx.loc[(tx["InvoiceDate"] >= TARGET_START) & (tx["InvoiceDate"] < TARGET_END)].copy()
    if tx_future.empty:
        raise ValueError("No UK transactions found in the original future outcome window (2010-06-01 to 2010-12-01).")
    future = tx_future.groupby("Customer ID")["Revenue"].sum().rename("m6_Revenue")
    merged = customers.merge(future, on="Customer ID", how="left", validate="one_to_one")
    merged["m6_Revenue"] = merged["m6_Revenue"].fillna(0)
    if merged["m6_Revenue"].nunique() < 3:
        raise ValueError("At least three distinct future revenue values are required for original target clustering.")
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    merged["LTVCluster"] = km.fit_predict(np.log1p(merged[["m6_Revenue"]]))
    merged = order_cluster("LTVCluster", "m6_Revenue", merged, ascending=True)
    X = merged[FEATURE_COLUMNS].copy()
    y = (merged["LTVCluster"] == 2).astype("int64")
    counts = y.value_counts()
    if y.nunique() != 2 or counts.min() < 2:
        raise ValueError("Both future-value classes need at least two customers for stratified model evaluation.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    models = {
      "LogisticRegression": (LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
                             {"classifier__C": [0.1, 1, 10]}),
      "RandomForest": (RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1),
                       {"classifier__n_estimators": [100, 200], "classifier__max_depth": [4, 6, None], "classifier__min_samples_leaf": [2, 5]}),
      "DecisionTree": (DecisionTreeClassifier(class_weight="balanced", random_state=42),
                       {"classifier__max_depth": [3, 5, 7], "classifier__min_samples_leaf": [2, 5, 10]})}
    cv_splits = min(5, int(y_train.value_counts().min()))
    if cv_splits < 2: raise ValueError("Insufficient minority-class samples for cross-validation.")
    results, best_estimators, best_parameters = {}, {}, {}
    # Equivalent to GridSearchCV(scoring='f1', refit=True) but evaluated
    # sequentially to avoid joblib process-pool hangs in constrained hosts.
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    cv_indices = list(cv.split(X_train, y_train))
    for name, (estimator, grid) in models.items():
        pre = ColumnTransformer([("num", StandardScaler(), numeric)], remainder="drop")
        base_pipe = Pipeline([("preprocessor", pre), ("classifier", estimator)])
        param_names = list(grid)
        best_score, best_pipe, best_params = -1.0, None, None
        for values in product(*(grid[k] for k in param_names)):
            params = dict(zip(param_names, values))
            fold_scores = []
            for train_idx, valid_idx in cv_indices:
                candidate = clone(base_pipe).set_params(**params)
                candidate.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
                fold_pred = candidate.predict(X_train.iloc[valid_idx])
                fold_scores.append(f1_score(y_train.iloc[valid_idx], fold_pred, zero_division=0))
                del candidate
            gc.collect()
            mean_score = float(np.mean(fold_scores))
            if mean_score > best_score:
                best_score, best_params = mean_score, params
        best_pipe = clone(base_pipe).set_params(**best_params)
        best_pipe.fit(X_train, y_train)
        results[name], best_estimators[name], best_parameters[name] = best_score, best_pipe, best_params
    best_name = max(results, key=results.get); model = best_estimators[best_name]
    pred = model.predict(X_test); prob = model.predict_proba(X_test)[:, 1]
    metrics = {"selected_model": best_name, "cv_f1": results[best_name], "best_parameters": best_parameters[best_name], "model_cv_f1_by_candidate": results, "test_f1": float(f1_score(y_test, pred, zero_division=0)),
               "test_accuracy": float(accuracy_score(y_test, pred)), "test_precision": float(precision_score(y_test, pred, zero_division=0)),
               "test_recall": float(recall_score(y_test, pred, zero_division=0)),
               "test_roc_auc": float(roc_auc_score(y_test, prob)) if y_test.nunique() == 2 else None,
               "test_average_precision": float(average_precision_score(y_test, prob)),
               "confusion_matrix": confusion_matrix(y_test, pred, labels=[0,1]).tolist(),
               "class_definition": "Highest of three future-revenue K-Means clusters vs the other two",
               "feature_columns": FEATURE_COLUMNS, "model_training_customers": len(X_train), "model_test_customers": len(X_test),
               "model_evaluation_note": "Baseline notebook procedure; future-outcome cluster labels are formed before train/test split."}
    # Notebook target labels are used for the historic evaluation cohort; probability prediction
    # is exposed only for customers with the exact feature schema.
    scored = merged.copy()
    scored["HighValuePrediction"] = model.predict(X)
    scored["HighValueProbability"] = model.predict_proba(X)[:, 1]
    importance = _feature_importance(model)
    return scored, metrics, importance

def _feature_importance(model) -> pd.DataFrame:
    pre = model.named_steps["preprocessor"]
    names = pre.get_feature_names_out()
    clf = model.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        values = np.abs(clf.coef_[0])
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])
    return pd.DataFrame({"Feature": names, "Importance": values}).sort_values("Importance", ascending=False).reset_index(drop=True)

def run_valuepilot(raw: pd.DataFrame) -> dict:
    tx, quality = preprocess_transactions(raw)
    customers, historical_meta = build_historical_customer_value(tx)
    model_metrics, importance = None, pd.DataFrame(columns=["Feature", "Importance"])
    future_revenue_total = None
    try:
        scored, model_metrics, importance = train_future_value_classifier(tx, customers)
        future_revenue_total = float(scored["m6_Revenue"].sum())
    except ValueError as exc:
        # Historical segmentation remains useful when the client file lacks the
        # original future-outcome window or enough valid target classes.
        scored = customers.copy()
        scored["m6_Revenue"] = np.nan
        scored["LTVCluster"] = np.nan
        scored["HighValuePrediction"] = np.nan
        scored["HighValueProbability"] = np.nan
        quality["predictive_classification_unavailable_reason"] = str(exc)
    return {"transactions": tx, "customers": scored, "quality": quality,
            "historical_meta": historical_meta, "model_metrics": model_metrics,
            "feature_importance": importance,
            "segment_summary": scored.groupby("Segment", observed=False).agg(
                CustomerCount=("Customer ID", "nunique"), AvgRecency=("Recency", "mean"),
                AvgFrequency=("Frequency", "mean"), AvgRevenue=("Revenue", "mean"),
                HistoricalRevenue=("Revenue", "sum")).reset_index(),
            "future_revenue_total": future_revenue_total,
            "future_period_start": str(TARGET_START.date()), "future_period_end_exclusive": str(TARGET_END.date())}
