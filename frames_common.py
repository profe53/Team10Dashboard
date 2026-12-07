"""Shared logic for Streamlit frames (no Streamlit imports)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd

DECISION = "how many bikes to have in service for tomorrow's busiest hours"

WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WEEKDAY_NAMES_LONG = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def rentals_column(df: pd.DataFrame) -> str:
    if "rentals" in df.columns:
        return "rentals"
    if "actual" in df.columns:
        return "actual"
    raise KeyError("df needs a rentals or actual column")


def ensure_dates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "date" not in out.columns:
        out["date"] = pd.to_datetime(out["hour_start"]).dt.date
    return out


def cv_metrics(results: dict) -> tuple[float, float, float | None, float | None, int, str]:
    cv = results["cv"]
    lo, hi = cv.get("mae_interval_95", (None, None))
    return (
        float(cv["mae"]),
        float(cv["rmse"]),
        float(lo) if lo is not None else None,
        float(hi) if hi is not None else None,
        int(cv["folds"]),
        str(cv.get("interval_method", "")),
    )


def daily_predicted_total(df: pd.DataFrame, day: dt.date) -> float:
    col_r = rentals_column(df)
    day_df = df[df["date"] == day]
    return float(day_df["predicted"].sum())


def daily_actual_total(df: pd.DataFrame, day: dt.date) -> float:
    col_r = rentals_column(df)
    day_df = df[df["date"] == day]
    return float(day_df[col_r].sum())


def day_change_vs_previous_actual(df: pd.DataFrame, day: dt.date) -> tuple[float, float, float]:
    """Returns (predicted total, previous day actual total, delta)."""
    pred = daily_predicted_total(df, day)
    prev = day - dt.timedelta(days=1)
    prev_actual = daily_actual_total(df, prev)
    return pred, prev_actual, pred - prev_actual


def weekday_weekend_means(df: pd.DataFrame) -> tuple[float, float]:
    col_r = rentals_column(df)
    wd = df[df["day_of_week"].isin(range(5))][col_r].mean()
    we = df[df["day_of_week"].isin([5, 6])][col_r].mean()
    return float(wd), float(we)


def format_change_line(delta: float) -> tuple[str, str]:
    if delta >= 0:
        return f"▲ +{delta:,.0f} vs. day before", "green"
    return f"▼ −{abs(delta):,.0f} vs. day before", "red"


def date_range_label(df: pd.DataFrame) -> str:
    start = pd.to_datetime(df["hour_start"]).min()
    end = pd.to_datetime(df["hour_start"]).max()
    return f"{start.strftime('%b %Y')} – {end.strftime('%b %Y')}"


def build_calendar_matrices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """
  Weekly calendar grid: rows = weeks (Mon–Sun), columns = weekdays.
  Returns z (actual daily totals), date_grid (object dates), week_labels, valid_mask.
    """
    df = ensure_dates(df)
    col_r = rentals_column(df)
    daily = df.groupby("date", as_index=True)[col_r].sum()
    if daily.empty:
        return np.array([[]]), np.array([[]]), [], np.array([[]], dtype=bool)

    dates = pd.to_datetime(pd.Series(daily.index))
    min_d = dates.min().normalize()
    max_d = dates.max().normalize()
    start = min_d - pd.Timedelta(days=int(min_d.dayofweek))
    end = max_d + pd.Timedelta(days=(6 - int(max_d.dayofweek)))

    weeks: list[list[float]] = []
    date_grid: list[list[Any]] = []
    week_labels: list[str] = []
    valid: list[list[bool]] = []

    cursor = start
    while cursor <= end:
        row_z: list[float] = []
        row_dates: list[Any] = []
        row_valid: list[bool] = []
        for dow in range(7):
            d = (cursor + pd.Timedelta(days=dow)).date()
            if d in daily.index:
                row_z.append(float(daily.loc[d]))
                row_dates.append(d)
                row_valid.append(True)
            else:
                row_z.append(np.nan)
                row_dates.append(None)
                row_valid.append(False)
        weeks.append(row_z)
        date_grid.append(row_dates)
        week_labels.append(cursor.strftime("%b %d, %Y"))
        valid.append(row_valid)
        cursor += pd.Timedelta(days=7)

    return (
        np.array(weeks, dtype=float),
        np.array(date_grid, dtype=object),
        week_labels,
        np.array(valid, dtype=bool),
    )


def parse_calendar_selection(
    selection: Any,
    date_grid: np.ndarray,
    valid: np.ndarray,
) -> dt.date | None:
    if selection is None:
        return None
    sel = getattr(selection, "selection", None)
    if not sel:
        return None
    points = getattr(sel, "points", None) or []
    if not points:
        return None
    pt = points[0]
    row = pt.get("point_index", pt.get("pointNumber"))
    if row is None:
        y_val = pt.get("y")
        if y_val is not None and hasattr(y_val, "__iter__") and not isinstance(y_val, str):
            row = int(y_val) if not isinstance(y_val, (list, tuple)) else None
    x_val = pt.get("x")
    col = None
    if x_val in WEEKDAY_NAMES:
        col = WEEKDAY_NAMES.index(str(x_val))
    elif isinstance(x_val, (int, float)):
        col = int(x_val)
    if row is None or col is None:
        # plotly heatmap often gives curve/point indices
        curve = pt.get("curve_number", 0)
        row = pt.get("y") if isinstance(pt.get("y"), int) else row
        if isinstance(pt.get("point_index"), int):
            flat = valid.ravel()
            idx = pt["point_index"]
            if 0 <= idx < flat.size:
                r, c = divmod(idx, 7)
                row, col = r, c
    if row is None or col is None:
        return None
    row_i, col_i = int(row), int(col)
    if not (0 <= row_i < date_grid.shape[0] and 0 <= col_i < date_grid.shape[1]):
        return None
    if not valid[row_i, col_i]:
        return None
    d = date_grid[row_i, col_i]
    if d is None:
        return None
    if isinstance(d, dt.datetime):
        return d.date()
    if isinstance(d, pd.Timestamp):
        return d.date()
    return d


def ensure_lag_24h(df: pd.DataFrame, val_path: str | None = None) -> pd.DataFrame:
    if "lag_24h" in df.columns:
        return df
    if val_path is None:
        return df
    val = pd.read_csv(val_path, parse_dates=["hour_start"])
    if "lag_24h" not in val.columns:
        return df
    merged = df.merge(val[["hour_start", "lag_24h"]], on="hour_start", how="left")
    return merged