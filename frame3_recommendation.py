"""
Frame 3 — busiest hours and hourly watch list (Streamlit + Plotly).

Run: streamlit run frame3_recommendation.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui_theme import plotly_layout_kwargs, recommendation_box

REQUIRED_CSV_COLUMNS = ("hour_start", "rentals", "predicted", "lag_24h")
REQUIRED_JSON_KEYS = ("cv_mae", "cv_rmse")

C_BLUE = "#378ADD"
C_GREY = "#B4B2A9"
C_GREEN = "#639922"
C_AMBER = "#EF9F27"
C_RED = "#E24B4A"
C_REC_BG = "#e8f2fc"
C_REC_TEXT = "#0c447c"


def format_rentals_whole(value: float | int | None) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Not available"
    return f"{int(round(float(value))):,}"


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


def _compact_peak_range(h_first: int, h_last: int) -> str:
    """e.g. hours 16–18 → '4–7 PM' style when consecutive."""
    end_display = _hour_label((h_last + 1) % 24)
    start_display = _hour_label(h_first)
    if "AM" in start_display and "AM" in end_display:
        return f"{start_display.split()[0]}–{end_display}"
    if "PM" in start_display and "PM" in end_display:
        return f"{start_display.split()[0]}–{end_display}"
    return f"{start_display}–{end_display}"


def _date_bounds(df: pd.DataFrame) -> tuple[date, date]:
    return df["hour_start"].dt.date.min(), df["hour_start"].dt.date.max()


def _rows_for_day(df: pd.DataFrame, selected_date: date) -> pd.DataFrame:
    return df[df["hour_start"].dt.date == selected_date].copy()


def _mae_per_hour_range(results: dict) -> tuple[float, float]:
    cv = results.get("cv")
    if isinstance(cv, dict):
        folds = cv.get("fold_scores") or []
        if folds:
            maes = [float(f["mae"]) for f in folds if "mae" in f]
            if maes:
                return min(maes), max(maes)
    lo, hi = results["cv_mae_interval"]
    return float(lo), float(hi)


def _percentiles_actual(df: pd.DataFrame) -> tuple[float, float]:
    rentals = df["rentals"].dropna()
    if rentals.empty:
        return float("nan"), float("nan")
    return float(rentals.quantile(0.25)), float(rentals.quantile(0.75))


def _busiest_three_hours(day_rows: pd.DataFrame) -> pd.DataFrame:
    work = day_rows.copy()
    work["hour"] = work["hour_start"].dt.hour
    return (
        work.sort_values(["predicted", "hour"], ascending=[False, True])
        .head(3)
        .sort_values("hour")
    )


def _peak_three_hour_window(pred_by_hour: pd.Series) -> list[int]:
    """Three consecutive hours with the highest total forecast."""
    best_start = 0
    best_sum = float("-inf")
    for h in range(22):
        vals = [pred_by_hour.get(h + i) for i in range(3)]
        if any(pd.isna(v) for v in vals):
            continue
        total = float(vals[0]) + float(vals[1]) + float(vals[2])
        if total > best_sum:
            best_sum = total
            best_start = h
    if best_sum == float("-inf"):
        return []
    return [best_start, best_start + 1, best_start + 2]


def _predicted_by_hour(day_rows: pd.DataFrame) -> pd.Series:
    work = day_rows.copy()
    work["hour"] = work["hour_start"].dt.hour
    by_hour = work.groupby("hour")["predicted"].mean()
    return by_hour.reindex(range(24))


def _hour_lookup(day_rows: pd.DataFrame) -> dict[int, pd.Series]:
    work = day_rows.copy()
    work["hour"] = work["hour_start"].dt.hour
    work = work.sort_values("hour_start").drop_duplicates("hour", keep="first")
    return {int(r.hour): r for r in work.itertuples()}


def _classify_hour(
    pred: float,
    lag: float,
    cv_mae: float,
    p25: float,
    p75: float,
) -> tuple[str, str, str]:
    """Return (background hex, tag text, priority name)."""
    if pd.isna(pred) or pd.isna(lag):
        return C_GREY, "n/a", "missing"
    if abs(float(pred) - float(lag)) > cv_mae:
        return C_RED, "check", "red"
    if pred < p25:
        return C_AMBER, "quiet", "amber"
    if pred > p75:
        return C_AMBER, "busy", "amber"
    return C_GREEN, "normal", "green"


def _rentals_total_range(total: float, n_hours: int, mae_hi: float) -> str:
    t = float(total)
    n = max(int(n_hours), 1)
    low = max(0.0, t - n * mae_hi)
    high = t + n * mae_hi
    return f"{int(round(low)):,}–{int(round(high)):,} rentals"


def _recommendation_lines(
    top3_hours: list[int],
    peak_sum: float | None,
    mae_lo: float,
    mae_hi: float,
) -> tuple[str, str]:
    labels_time_order = [_hour_label(h) for h in sorted(top3_hours)]
    earliest = _hour_label(min(top3_hours))

    if len(top3_hours) == 3:
        h0, h1, h2 = sorted(top3_hours)
        if h2 - h0 == 2 and h1 - h0 == 1:
            peak_range = _compact_peak_range(h0, h2)
            main = (
                f"Recommendation: peak {peak_range}. "
                f"Finish rebalancing before {earliest}."
            )
        else:
            h1l, h2l, h3l = labels_time_order
            main = (
                f"Recommendation: busiest hours are {h1l}, {h2l}, {h3l}. "
                f"Finish rebalancing before {earliest}."
            )
    elif top3_hours:
        listed = ", ".join(labels_time_order)
        main = (
            f"Recommendation: busiest hours are {listed}. "
            f"Finish rebalancing before {earliest}."
        )
    else:
        main = "Recommendation: Not available"

    n_peak = len(top3_hours) if top3_hours else 3
    if peak_sum is None:
        sub = "Expect about Not available rentals across these busiest hours."
    else:
        band = _rentals_total_range(peak_sum, n_peak, mae_hi)
        sub = f"Expect about {band} across these busiest hours."
    return main, sub


def _busiest_bar_chart(pred_series: pd.Series, busiest_hour_set: set[int]) -> go.Figure:
    hours = list(range(24))
    values = [pred_series.get(h) for h in hours]
    colors = [C_BLUE if h in busiest_hour_set and pd.notna(values[h]) else C_GREY for h in hours]
    text = [
        format_rentals_whole(values[h]) if h in busiest_hour_set and pd.notna(values[h]) else ""
        for h in hours
    ]
    fig = go.Figure(
        go.Bar(
            x=[_hour_label(h) for h in hours],
            y=[v if pd.notna(v) else None for v in values],
            customdata=hours,
            marker_color=colors,
            text=text,
            textposition="outside",
            hovertemplate="Hour: %{x}<br>Forecast: %{y:,.0f} rentals<extra></extra>",
        )
    )
    fig.update_layout(
        **plotly_layout_kwargs(
            height=280,
            margin=dict(l=20, r=20, t=30, b=40),
            extra={
                "yaxis": dict(title="Forecast rentals per hour", rangemode="tozero"),
                "xaxis": dict(title=""),
                "showlegend": False,
            },
        )
    )
    return fig


def _watch_hours_html(
    hour_lookup: dict[int, pd.Series],
    cv_mae: float,
    p25: float,
    p75: float,
) -> tuple[str, dict[int, tuple[str, str]], list[str]]:
    """HTML grid, per-hour (tag, priority), red hour labels."""
    check_labels: list[str] = []
    states: dict[int, tuple[str, str]] = {}
    cells: list[str] = []

    for h in range(24):
        row = hour_lookup.get(h)
        if row is None:
            bg, tag, pri = C_GREY, "n/a", "missing"
            hover = f"Hour: {_hour_label(h)} — no row"
        else:
            pred, lag = float(row.predicted), float(row.lag_24h)
            bg, tag, pri = _classify_hour(pred, lag, cv_mae, p25, p75)
            diff = pred - lag if pd.notna(pred) and pd.notna(lag) else float("nan")
            if pd.isna(diff):
                diff_text = "Not available"
            else:
                d = int(round(diff))
                diff_text = f"+{d:,}" if d > 0 else f"−{abs(d):,}" if d < 0 else "0"
            hover = (
                f"Hour: {_hour_label(h)}&#10;"
                f"Forecast: {format_rentals_whole(pred)}&#10;"
                f"Yesterday: {format_rentals_whole(lag)}&#10;"
                f"Difference: {diff_text}"
            )
            if pri == "red":
                check_labels.append(_hour_label(h))
        states[h] = (tag, pri)
        cells.append(
            f'<div class="frame3-watch-cell" title="{hover}" style="background:{bg};">'
            f"{_hour_label(h)}<br><b>{tag}</b></div>"
        )

    grid = (
        '<div class="frame3-watch-wrap"><div class="frame3-watch-grid">'
        + "".join(cells)
        + "</div></div>"
    )
    return grid, states, check_labels


def _chart_selection_points(selection_response) -> list:
    if selection_response is None:
        return []
    selection = getattr(selection_response, "selection", None)
    points = getattr(selection, "points", None) if selection is not None else None
    if points:
        return list(points)
    if isinstance(selection_response, dict):
        return list(selection_response.get("selection", {}).get("points") or [])
    return []


def _chart_selection_made(selection_response) -> bool:
    return bool(_chart_selection_points(selection_response))


def _selected_hours_from_chart(selection_response) -> set[int]:
    label_to_hour = {_hour_label(h): h for h in range(24)}
    hours: set[int] = set()
    for pt in _chart_selection_points(selection_response):
        if isinstance(pt, dict):
            x = pt.get("x")
            custom = pt.get("customdata")
        else:
            x = getattr(pt, "x", None)
            custom = getattr(pt, "customdata", None)
        if custom is not None:
            try:
                hours.add(int(custom))
                continue
            except (TypeError, ValueError):
                pass
        if x is not None:
            if isinstance(x, str) and x in label_to_hour:
                hours.add(label_to_hour[x])
                continue
            try:
                hours.add(int(x))
            except (TypeError, ValueError):
                pass
    return hours


def render_frame3(df: pd.DataFrame, results: dict, selected_date: date) -> dict:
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
    cv_rmse = float(results["cv_rmse"])
    mae_lo, mae_hi = _mae_per_hour_range(results)
    typical_n = int(round(cv_mae))
    p25, p75 = _percentiles_actual(df)

    ts = pd.Timestamp(selected_date)
    st.subheader(f"Selected: {ts.strftime('%A, %B')} {ts.day}, {ts.year} · What to do")

    top3_df = _busiest_three_hours(day_rows)
    top3_hours = [int(h) for h in top3_df["hour"].tolist()]
    busiest_hour_set = set(top3_hours)
    busiest_labels = [_hour_label(h) for h in sorted(top3_hours)]

    pred_by_hour = _predicted_by_hour(day_rows)
    n_day_hours = int(pred_by_hour.notna().sum()) if pred_by_hour.notna().any() else 24
    day_total = float(pred_by_hour.sum(skipna=True)) if pred_by_hour.notna().any() else None
    peak_total = (
        float(top3_df["predicted"].sum(skipna=True))
        if not top3_df.empty and top3_df["predicted"].notna().any()
        else None
    )

    finish_by = _hour_label(min(top3_hours)) if top3_hours else "Not available"
    rec_main, rec_sub = _recommendation_lines(top3_hours, peak_total, mae_lo, mae_hi)

    st.markdown("**Busiest 3 hours**")
    st.markdown(
        """
        <style>
        div[data-testid="stVerticalBlockBorderWrapper"]:has(div[data-testid="stPlotlyChart"]) {
            border: 2px solid #378ADD !important;
            border-radius: 6px;
            padding: 0.35rem 0.5rem;
            max-width: 100%;
            overflow: hidden;
        }
        .frame3-watch-wrap {
            width: 100%;
            max-width: 100%;
            overflow-x: auto;
            box-sizing: border-box;
        }
        .frame3-watch-grid {
            display: grid;
            grid-template-columns: repeat(24, minmax(0, 1fr));
            gap: 3px;
            width: 100%;
            min-width: 0;
            box-sizing: border-box;
        }
        .frame3-watch-cell {
            box-sizing: border-box;
            text-align: center;
            border: 1px solid #ddd;
            border-radius: 4px;
            padding: 4px 1px;
            font-size: clamp(0.45rem, 0.85vw, 0.65rem);
            line-height: 1.1;
            min-width: 0;
            overflow: hidden;
            word-break: break-word;
        }
        @media (max-width: 720px) {
            .frame3-watch-grid {
                grid-template-columns: repeat(12, minmax(0, 1fr));
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    chart_mode = st.radio(
        "Chart highlight",
        options=("top3", "peak"),
        format_func=lambda m: (
            "Top 3 busiest hours" if m == "top3" else "Busiest 3-hour peak (consecutive)"
        ),
        horizontal=True,
        key=f"frame3_chart_mode_{selected_date.isoformat()}",
    )
    if chart_mode == "top3":
        chart_highlight = busiest_hour_set
        st.caption("Blue bars: the three single hours with the highest forecast.")
    else:
        peak_hours = _peak_three_hour_window(pred_by_hour)
        chart_highlight = set(peak_hours) if peak_hours else busiest_hour_set
        if peak_hours:
            labels = ", ".join(_hour_label(h) for h in peak_hours)
            st.caption(f"Blue bars: best consecutive 3-hour block ({labels}).")
        else:
            st.caption("Blue bars: top 3 busiest hours (no full 3-hour block in data).")

    with st.container(border=True):
        fig = _busiest_bar_chart(pred_by_hour, chart_highlight)
        st.plotly_chart(
            fig,
            width="stretch",
            key=f"frame3_busiest_chart_{selected_date.isoformat()}_{chart_mode}",
        )
    rec_bg, rec_text = recommendation_box()
    st.markdown(
        f'<div style="background:{rec_bg};color:{rec_text};padding:12px 14px;'
        f'border-radius:6px;margin:8px 0;">'
        f"<p style='margin:0;font-weight:700;'>{rec_main}</p>"
        f"<p style='margin:6px 0 0;font-size:0.92rem;'>{rec_sub}</p></div>",
        unsafe_allow_html=True,
    )

    hour_lookup = _hour_lookup(day_rows)
    st.markdown("**Hours to watch**")
    with st.container(border=True):
        if pd.isna(p25) or pd.isna(p75):
            st.write("Not available")
            watch_html, hour_states, check_hours = "", {}, []
        else:
            watch_html, hour_states, check_hours = _watch_hours_html(
                hour_lookup, cv_mae, p25, p75
            )
            st.markdown(watch_html, unsafe_allow_html=True)
            st.caption(
                f"Normal (P25–P75: {format_rentals_whole(p25)}–{format_rentals_whole(p75)} rentals per hour) · "
                f"Quiet (under P25) or busy (over P75) · "
                f"Forecast and yesterday differ by more than {typical_n}: check"
            )

    computed = {
        "date": selected_date,
        "busiest_hours": busiest_labels,
        "finish_by": finish_by,
        "day_total_forecast": day_total,
        "peak_total_forecast": peak_total,
        "check_hours": check_hours,
        "typical_error": typical_n,
        "mae_per_hour_low": mae_lo,
        "mae_per_hour_high": mae_hi,
        "day_hours": n_day_hours,
        "cv_mae": cv_mae,
        "cv_rmse": cv_rmse,
    }
    st.session_state["frame3_busiest_hour_set"] = busiest_hour_set
    st.session_state["frame3_hour_states"] = hour_states
    st.session_state["frame3_p25_p75"] = (p25, p75)
    return computed


def run_checks(
    df: pd.DataFrame,
    results: dict,
    selected_date: date,
    computed: dict,
) -> None:
    df = validate_scored_rows(df)
    validate_results(results)

    print("CHECK frame3 return dict:")
    print(computed)

    day_rows = _rows_for_day(df, selected_date)
    top3_df = _busiest_three_hours(day_rows)
    busiest_set = {int(h) for h in top3_df["hour"].tolist()}
    blue_hours = set(st.session_state.get("frame3_busiest_hour_set", busiest_set))
    labels_from_set = {_hour_label(h) for h in blue_hours}
    labels_returned = set(computed.get("busiest_hours", []))
    match = labels_from_set == labels_returned == {_hour_label(h) for h in busiest_set}
    print(f"CHECK three blue bars / busiest_hours: {match} hours={sorted(busiest_set)} labels={computed.get('busiest_hours')}")

    hour_lookup = _hour_lookup(day_rows)
    cv_mae = float(results["cv_mae"])
    p25, p75 = st.session_state.get("frame3_p25_p75", _percentiles_actual(df))
    hour_states = st.session_state.get("frame3_hour_states", {})
    priority_ok = True
    if not pd.isna(p25) and not pd.isna(p75):
        for h in range(24):
            row = hour_lookup.get(h)
            if row is None:
                continue
            expected_bg, expected_tag, expected_pri = _classify_hour(
                float(row.predicted),
                float(row.lag_24h),
                cv_mae,
                float(p25),
                float(p75),
            )
            got_tag, got_pri = hour_states.get(h, ("", "missing"))
            if got_pri != expected_pri or got_tag != expected_tag:
                priority_ok = False
                print(
                    f"  mismatch hour {h}: expected {expected_pri}/{expected_tag}, got {got_pri}/{got_tag}"
                )
    print(f"CHECK each hour has exactly one priority (red > amber > green): {priority_ok}")

    print(
        f"CHECK P25/P75 from file actual rentals: P25={p25:.2f} P75={p75:.2f} "
        f"(reference on val.csv: 100 and 610)"
    )
    print(f"CHECK typical_error == round(cv_mae): {computed.get('typical_error')} == {int(round(cv_mae))}")


if __name__ == "__main__":
    st.set_page_config(page_title="Cyclistic — frame 3", layout="wide")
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

    computed = render_frame3(scored, results, selected)
    run_checks(scored, results, selected, computed)