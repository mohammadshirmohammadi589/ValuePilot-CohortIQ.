"""Plotly presentation helpers; these never alter analytical source data."""

import pandas as pd


def plotly_safe_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """Return a display-only copy with JSON-safe row/column labels.

    CohortIQ intentionally uses pandas Period values for monthly cohort labels.
    Plotly's JSON encoder does not serialize Period objects, so convert labels
    to their string representation only in the chart input. Values and the
    original analytical DataFrame remain unchanged.
    """
    display = matrix.copy()
    display.index = display.index.map(str)
    display.columns = display.columns.map(str)
    return display
