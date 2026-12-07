"""
Frame 2 — one day's hourly forecast (Streamlit + Plotly).

Run: streamlit run frame2_pick_a_day.py
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui_theme import plotly_layout_kwargs

REQUIRED_CSV_COLUMNS = ("hour_start", "rentals", "predicted", "lag_24h")
REQUIRED_JSON_KEYS = ("cv_mae", "cv_rmse")

C_FORECAST = "#378ADD"
C_YESTERDAY = "#888780"
C_GREEN = "#639922"
C_RED = "#E24B4A"
C_MUTED = "#6e6e6e"

X_TICK_HOURS = (0, 6, 12, 18, 23)
X_TICK_LABELS = ("12 AM", "6 AM", "12 PM", "6 PM", "11 PM")


def format_rentals_whole(value: float | int | None) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Not available"
    return f"{int(round(float(value))):,}"


def format_signed_delta(value: float | None) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Not available"
    v = int(round(float(value)))
    return f"+{v:,}" if v > 0 else f"−{abs(v):,}" if v < 0 else "0"


def stop_with_schema_error(kind: str, found: object, expected: str) -> None:
    message = (
        f"{kind} schema mismatch.\n"
        f"Expected: {expected}\n"
        f"Found: {found!r}"
    )
    print(message, file=sys.stderr)
    st.error(message)
    st.stop()


def validate_scored_rows(df: pd.DataFrame) -> pd.DataFrame:
    found_cols = list(df.columns)
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
    if missing:
        stop_with_schema_error(
            "p2p_scored_rows.csv",
            {"columns": found_cols},
            f"columns {list(REQUIRED_CSV_COLUMNS)}",
        )
    out = df.copy()
    out["hour_start"] = pd.to_datetime(out["hour_start"])
    return out


def validate_results(results: dict) -> dict:
    if not isinstance(results, dict):
        stop_with_schema_error("p2p_results.json", type(results).__name__, "a JSON object")
    missing = [k for k in REQUIRED_JSON_KEYS if k not in results]
    if missing:
        stop_with_schema_error(
            "p2p_results.json",
            {"top_level_keys": sorted(results.keys())},
            f"keys {list(REQUIRED_JSON_KEYS)}",
        )
    return results


def load_inputs(work_dir: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(work_dir / "p2p_scored_rows.csv")
    with open(work_dir / "p2p_results.json", encoding="utf-8") as f:
        results = json.load(f)
    return validate_scored_rows(df), validate_results(results)


def _hour_label(h: int) -> str:
    h = int(h) % 24
    if h == 0:
        return "12 AM"
    if h == 12:
        return "12 PM"
    return f"{h % 12} {'AM' if h < 12 else 'PM'}"


def _date_bounds(df: pd.DataFrame) -> tuple[date, date]:
    dmin = df["hour_start"].dt.date.min()
    dmax = df["hour_start"].dt.date.max()
    return dmin, dmax


def _rows_for_day(df: pd.DataFrame, selected_date: date) -> pd.DataFrame:
    day = df[df["hour_start"].dt.date == selected_date].copy()
    return day.sort_values("hour_start")


def _previous_day_actual_total(df: pd.DataFrame, selected_date: date) -> float | None:
    prev = selected_date - timedelta(days=1)
    prev_rows = df[df["hour_start"].dt.date == prev]
    if prev_rows.empty:
        return None
    total = prev_rows["rentals"].sum()
    return None if pd.isna(total) else float(total)


def _predicted_day_total(day_rows: pd.DataFrame) -> float | None:
    work = day_rows.copy()
    work["hour"] = work["hour_start"].dt.hour
    by_hour = work.groupby("hour")["predicted"].mean()
    if not by_hour.notna().any():
        return None
    return float(by_hour.sum(skipna=True))


def _day_card_metrics(
    day_rows: pd.DataFrame,
    prev_actual_total: float | None,
) -> dict:
    predicted_total = _predicted_day_total(day_rows)

    delta_label = "Not available"
    delta_color = C_MUTED
    if predicted_total is not None and prev_actual_total is not None:
        delta = predicted_total - prev_actual_total
        if delta >= 0:
            delta_label = f"▲ +{format_rentals_whole(delta)} vs. day before"
            delta_color = C_GREEN
        else:
            delta_label = f"▼ −{format_rentals_whole(abs(delta))} vs. day before"
            delta_color = C_RED

    return {
        "predicted_total": predicted_total,
        "delta_label": delta_label,
        "delta_color": delta_color,
    }


def _build_hourly_chart(
    day_rows: pd.DataFrame,
    cv_mae: float,
    typical_n: int,
) -> tuple[go.Figure, str, str | None]:
    """Return figure, summary line under chart, optional missing-lag message."""
    work = day_rows.copy()
    work["hour"] = work["hour_start"].dt.hour
    work = work.sort_values("hour")

    hours = work["hour"].to_numpy()
    pred = work["predicted"].to_numpy(dtype=float)
    lag = work["lag_24h"].to_numpy(dtype=float)
    actual = work["rentals"].to_numpy(dtype=float)

    upper = pred + cv_mae
    lower = np.clip(pred - cv_mae, 0, None)

    missing_lag = np.isnan(lag).any()
    lag_plot = lag.copy()
    # Plotly skips gaps when y is NaN and connectgaps=False.

    diff = pred - lag
    hour_names = [_hour_label(int(h)) for h in hours]

    hover_forecast = [
        (
            f"Hour: {name}<br>"
            f"Forecast: {format_rentals_whole(p)} rentals<br>"
            f"Yesterday: {format_rentals_whole(y)}<br>"
            f"Difference: {format_signed_delta(d)}<br>"
            f"Actual: {format_rentals_whole(a)}"
        )
        for name, p, y, d, a in zip(hour_names, pred, lag, diff, actual)
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=hours,
            y=upper,
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=lower,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(55, 138, 221, 0.15)",
            name=f"±{typical_n} typical error",
            hovertemplate=(
                "Band uses the overall cross-validated MAE; it is not an hourly interval."
                "<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=pred,
            mode="lines+markers",
            name="Forecast",
            line=dict(color=C_FORECAST, width=2.5),
            marker=dict(size=5, color=C_FORECAST),
            text=hover_forecast,
            hovertemplate="%{text}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=lag_plot,
            mode="lines",
            name="Same hour yesterday",
            line=dict(color=C_YESTERDAY, width=2, dash="dash"),
            connectgaps=False,
            text=hover_forecast,
            hovertemplate="%{text}<extra></extra>",
        )
    )

    fig.update_layout(
        **plotly_layout_kwargs(
            height=420,
            margin=dict(l=50, r=20, t=50, b=80),
            extra={
                "title": "Hourly forecast vs. same hour yesterday",
                "xaxis": dict(
                    title="",
                    tickmode="array",
                    tickvals=list(X_TICK_HOURS),
                    ticktext=list(X_TICK_LABELS),
                    range=[-0.5, 23.5],
                ),
                "yaxis": dict(title="Rentals per hour", rangemode="tozero"),
                "legend": dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.18,
                    xanchor="center",
                    x=0.5,
                ),
            },
        )
    )

    forecast_total = _predicted_day_total(day_rows)
    lag_finite = lag[~np.isnan(lag)]
    yesterday_total = float(np.sum(lag_finite)) if lag_finite.size else None

    if forecast_total is not None and yesterday_total is not None:
        z = forecast_total - yesterday_total
        summary = (
            f"Forecast total {format_rentals_whole(forecast_total)} vs. "
            f"yesterday's actual {format_rentals_whole(yesterday_total)} "
            f"({format_signed_delta(z)})"
        )
    else:
        summary = "Forecast total Not available vs. yesterday's actual Not available (Not available)"

    lag_msg = "Some hours are missing same-hour-yesterday values." if missing_lag else None
    return fig, summary, lag_msg


def _chart_selection_made(selection_response) -> bool:
    if selection_response is None:
        return False
    selection = getattr(selection_response, "selection", None)
    points = getattr(selection, "points", None) if selection is not None else None
    if points:
        return True
    if isinstance(selection_response, dict):
        return bool(selection_response.get("selection", {}).get("points"))
    return False


def render_frame2(df: pd.DataFrame, results: dict, selected_date: date) -> None:
    df = validate_scored_rows(df)
    results = validate_results(results)

    dmin, dmax = _date_bounds(df)
    if selected_date < dmin or selected_date > dmax:
        st.error("No data for this day")
        st.stop()

    day_rows = _rows_for_day(df, selected_date)
    if day_rows.empty:
        st.error("No data for this day")
        st.stop()

    cv_mae = float(results["cv_mae"])
    typical_n = int(round(cv_mae))

    ts = pd.Timestamp(selected_date)
    subheader = (
        f"Selected: {ts.strftime('%A, %B')} {ts.day}, {ts.year} · "
        "What the model would have said the night before"
    )
    st.subheader(subheader)

    prev_actual = _previous_day_actual_total(df, selected_date)
    card = _day_card_metrics(day_rows, prev_actual)

    left, right = st.columns([35, 65], gap="medium")

    with left:
        st.markdown("**Total rentals**")
        with st.container(border=True):
            st.caption("Selected day, whole system")
            if card["predicted_total"] is None:
                st.markdown("Not available")
            else:
                st.markdown(
                    f'<p style="font-size:1.75rem;font-weight:700;color:{C_FORECAST};">'
                    f'{format_rentals_whole(card["predicted_total"])} rentals</p>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<p style="color:{card["delta_color"]};font-weight:600;">{card["delta_label"]}</p>',
                    unsafe_allow_html=True,
                )
            st.caption(f"Typical error ±{typical_n} per hour")

    with right:
        st.markdown(
            """
            <style>
            [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stPlotlyChart"]) {
                border: 2px solid #378ADD !important;
                border-radius: 6px;
                padding: 0.5rem 0.75rem 0.25rem;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            fig, summary, lag_msg = _build_hourly_chart(day_rows, cv_mae, typical_n)
            st.plotly_chart(
                fig,
                width="stretch",
                key=f"frame2_hour_chart_{selected_date.isoformat()}",
            )
        st.caption(summary)
        if len(day_rows) < 24:
            st.caption("Some hours are missing for this day.")
        if lag_msg:
            st.caption(lag_msg)

    st.session_state["frame2_typical_n"] = typical_n
    st.session_state["frame2_cv_mae"] = cv_mae


def run_checks(df: pd.DataFrame, results: dict, selected_date: date) -> None:
    df = validate_scored_rows(df)
    results = validate_results(results)

    day_rows = _rows_for_day(df, selected_date)
    if day_rows.empty:
        print(f"CHECK busiest hours: no rows for {selected_date}")
        return

    top3 = day_rows.nlargest(3, "predicted")
    print(f"CHECK three busiest forecast hours for {selected_date}:")
    for row in top3.itertuples():
        lag_val = row.lag_24h
        lag_disp = "NaN" if pd.isna(lag_val) else lag_val
        print(
            f"  hour_start={row.hour_start} predicted={row.predicted} lag_24h={lag_disp}"
        )

    typical_n = int(round(float(results["cv_mae"])))
    print(f"CHECK legend ±N uses round(cv_mae): N={typical_n} (cv_mae={float(results['cv_mae'])})")


if __name__ == "__main__":
    st.set_page_config(page_title="Cyclistic — frame 2", layout="wide")
    work_dir = Path(__file__).resolve().parent
    scored, results = load_inputs(work_dir)
    dmin, dmax = _date_bounds(scored)

    picked = st.date_input(
        "Day to view",
        value=dmax,
        min_value=dmin,
        max_value=dmax,
    )
    selected = picked if isinstance(picked, date) else pd.Timestamp(picked).date()

    run_checks(scored, results, selected)
    render_frame2(scored, results, selected)