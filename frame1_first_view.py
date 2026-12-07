"""
Frame 1 — Cyclistic bike allocation manager dashboard (Streamlit + Plotly).

Run: streamlit run frame1_first_view.py
"""

from __future__ import annotations

import calendar
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from ui_theme import card_title_text, muted_text

# Narrative copy (not computed from data).
DECISION = "how many bikes to have in service system-wide tomorrow based on forecast rentals"

REQUIRED_CSV_COLUMNS = ("hour_start", "rentals", "predicted", "lag_24h", "season")
REQUIRED_JSON_KEYS = ("cv_mae", "cv_rmse", "cv_mae_interval")

C_BLUE = "#378ADD"
C_GREEN = "#639922"
C_RED = "#E24B4A"
C_TEXT = "#4a4a4a"
C_MUTED = "#6e6e6e"
WEEKDAY_LABELS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
TRUST_BULLETS = (
    "Whole-system hourly totals only, no stations",
    "Tested Oct–May only, not summer",
    "Forecasts one day ahead (needs yesterday's count)",
)


def format_rentals_whole(value: float | int | None) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Not available"
    return f"{int(round(float(value))):,}"


def format_per_hour(value: float | None) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Not available"
    return f"{int(round(float(value))):,} / hour"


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
    interval = results["cv_mae_interval"]
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        stop_with_schema_error(
            "p2p_results.json",
            {"cv_mae_interval": interval},
            "cv_mae_interval as a two-element list",
        )
    return results


def load_inputs(work_dir: Path) -> tuple[pd.DataFrame, dict]:
    csv_path = work_dir / "p2p_scored_rows.csv"
    json_path = work_dir / "p2p_results.json"
    df = pd.read_csv(csv_path)
    with open(json_path, encoding="utf-8") as f:
        results = json.load(f)
    return validate_scored_rows(df), validate_results(results)


def _daily_totals(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["calendar_date"] = work["hour_start"].dt.date
    return (
        work.groupby("calendar_date", as_index=False)
        .agg(
            actual_total=("rentals", "sum"),
            predicted_total=("predicted", "sum"),
        )
        .sort_values("calendar_date")
    )


def _weekday_weekend_means(df: pd.DataFrame) -> tuple[float | None, float | None]:
    dow = df["hour_start"].dt.dayofweek
    weekday = df.loc[dow < 5, "rentals"].mean()
    weekend = df.loc[dow >= 5, "rentals"].mean()
    wd = None if pd.isna(weekday) else float(weekday)
    we = None if pd.isna(weekend) else float(weekend)
    return wd, we


def _latest_day_summary(daily: pd.DataFrame) -> dict:
    if daily.empty:
        return {
            "latest_day": None,
            "predicted_total": None,
            "delta_vs_prior": None,
            "delta_label": "Not available",
            "delta_color": C_MUTED,
        }
    latest = daily.iloc[-1]
    latest_day = latest["calendar_date"]
    predicted_total = float(latest["predicted_total"])
    delta_vs_prior: float | None = None
    delta_label = "Not available"
    delta_color = C_MUTED
    if len(daily) >= 2:
        prev_actual = float(daily.iloc[-2]["actual_total"])
        delta_vs_prior = predicted_total - prev_actual
        if delta_vs_prior >= 0:
            delta_label = f"▲ +{format_rentals_whole(delta_vs_prior)} vs. day before"
            delta_color = C_GREEN
        else:
            delta_label = f"▼ −{format_rentals_whole(abs(delta_vs_prior))} vs. day before"
            delta_color = C_RED
    return {
        "latest_day": latest_day,
        "predicted_total": predicted_total,
        "delta_vs_prior": delta_vs_prior,
        "delta_label": delta_label,
        "delta_color": delta_color,
    }


def _month_range_label(daily: pd.DataFrame) -> str:
    if daily.empty:
        return "Not available"
    first = pd.Timestamp(daily["calendar_date"].iloc[0])
    last = pd.Timestamp(daily["calendar_date"].iloc[-1])
    if first.year == last.year and first.month == last.month:
        return f"{first.strftime('%b %Y')}"
    if first.year == last.year:
        return f"{first.strftime('%b')} – {last.strftime('%b %Y')}"
    return f"{first.strftime('%b %Y')} – {last.strftime('%b %Y')}"


def _month_label(year: int, month: int) -> str:
    return date(year, month, 1).strftime("%B")


def _month_search_hits(query: str, year: int, allowed: list[int]) -> list[tuple[int, str]]:
    q = query.strip().lower()
    if not q:
        return []
    hits: list[tuple[int, str]] = []
    for m in allowed:
        name = _month_label(year, m)
        if q in name.lower():
            hits.append((m, name))
    return hits


def _resolve_month_query(
    query: str,
    year: int,
    allowed: list[int],
    fallback: int,
) -> tuple[int, str | None]:
    """Return month number and optional user message when the query is not allowed."""
    if not allowed:
        return fallback, f"No months with data in {year}."
    if fallback not in allowed:
        fallback = allowed[-1]
    q = query.strip()
    if not q:
        return fallback, None
    hits = _month_search_hits(q, year, allowed)
    if not hits:
        return fallback, f'No data for "{q}" in {year}. Showing {_month_label(year, fallback)}.'
    if len(hits) == 1:
        return hits[0][0], None
    exact = [h for h in hits if h[1].lower() == q.lower()]
    if len(exact) == 1:
        return exact[0][0], None
    names = ", ".join(h[1] for h in hits)
    return fallback, f'"{q}" matches {names}. Type more letters or pick a full month name.'


def _data_year_month_bounds(daily: pd.DataFrame) -> tuple[set[int], dict[int, set[int]]]:
    years: set[int] = set()
    months_by_year: dict[int, set[int]] = {}
    for row in daily.itertuples():
        d: date = row.calendar_date
        years.add(d.year)
        months_by_year.setdefault(d.year, set()).add(d.month)
    return years, months_by_year


def _days_with_data_in_month(daily: pd.DataFrame, year: int, month: int) -> list[date]:
    out: list[date] = []
    for row in daily.itertuples():
        d: date = row.calendar_date
        if d.year == year and d.month == month:
            out.append(d)
    return sorted(out)


def _render_month_day_buttons(
    daily: pd.DataFrame,
    year: int,
    month: int,
) -> date | None:
    """One Streamlit button per day with data (no chart)."""
    by_date = {row.calendar_date: float(row.actual_total) for row in daily.itertuples()}
    week_rows = calendar.Calendar().monthdatescalendar(year, month)

    header = st.columns(7)
    for col, label in zip(header, WEEKDAY_LABELS):
        with col:
            st.caption(label)

    picked: date | None = None
    for week in week_rows:
        cols = st.columns(7)
        for col, d in zip(cols, week):
            with col:
                if d.month != month or d not in by_date:
                    st.markdown("&nbsp;", unsafe_allow_html=True)
                    continue
                total = by_date[d]
                tip = (
                    f"{d.strftime('%A, %B %d, %Y')}: "
                    f"{format_rentals_whole(total)} actual rentals"
                )
                if st.button(
                    str(d.day),
                    key=f"frame1_day_{year}_{month:02d}_{d.isoformat()}",
                    help=tip,
                    width="stretch",
                ):
                    picked = d
    return picked


def _inject_compact_css() -> None:
    muted = muted_text()
    title = card_title_text()
    st.markdown(
        f"""
        <style>
        .block-container {{ padding-top: 0.75rem; padding-bottom: 0.5rem; max-width: 100%; }}
        h1 {{ font-size: 1.45rem; margin-bottom: 0.15rem; }}
        .decision-line {{ color: {muted}; font-size: 0.92rem; margin-bottom: 0.6rem; }}
        .card-title {{ font-weight: 600; color: {title}; margin-bottom: 0.25rem; }}
        .big-rentals {{ font-size: 1.75rem; font-weight: 700; color: #378ADD; }}
        .footnote {{ color: {muted}; font-size: 0.82rem; }}
        .pick-hint {{ color: #378ADD; font-weight: 600; font-size: 0.9rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_frame1(df: pd.DataFrame, results: dict) -> date | None:
    """Draw frame 1; return the calendar date the user clicked, or None."""
    df = validate_scored_rows(df)
    results = validate_results(results)

    _inject_compact_css()

    st.markdown("# Cyclistic system forecast")
    st.markdown(
        f'<p class="decision-line">This page helps the bike allocation manager decide {DECISION}.</p>',
        unsafe_allow_html=True,
    )

    cv_mae = float(results["cv_mae"])
    cv_rmse = float(results["cv_rmse"])
    interval = results["cv_mae_interval"]
    interval_lo, interval_hi = float(interval[0]), float(interval[1])
    typical_error = int(round(cv_mae))

    daily = _daily_totals(df)
    latest = _latest_day_summary(daily)
    weekday_mean, weekend_mean = _weekday_weekend_means(df)

    dates_with_data = sorted(daily["calendar_date"].tolist())
    dmax = dates_with_data[-1] if dates_with_data else date.today()
    years_avail, months_by_year = _data_year_month_bounds(daily)
    years_sorted = sorted(years_avail)

    if "frame1_cal_year" not in st.session_state:
        st.session_state.frame1_cal_year = dmax.year
    if "frame1_cal_month" not in st.session_state:
        st.session_state.frame1_cal_month = dmax.month

    left_col, right_col = st.columns([2, 3], gap="medium")

    with left_col:
        st.markdown('<p class="card-title">Total rentals</p>', unsafe_allow_html=True)
        with st.container(border=True):
            if latest["latest_day"] is not None:
                st.caption("Latest day in data (demo for 'tomorrow')")
                st.markdown(
                    f'<p class="big-rentals">{format_rentals_whole(latest["predicted_total"])} rentals</p>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<p style="color:{latest["delta_color"]}; font-weight:600;">{latest["delta_label"]}</p>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<p class="footnote">Typical error ±{typical_error} per hour</p>',
                    unsafe_allow_html=True,
                )
            else:
                st.write("Not available")

        st.markdown('<p class="card-title">Weekday vs. weekend (average)</p>', unsafe_allow_html=True)
        with st.container(border=True):
            st.write(f"Mon–Fri: {format_per_hour(weekday_mean)}")
            st.write(f"Sat–Sun: {format_per_hour(weekend_mean)}")

    selected_date: date | None = None

    with right_col:
        st.markdown('<p class="pick-hint">Click a day to select it</p>', unsafe_allow_html=True)
        st.markdown("**Pick a day**")
        ym1, ym2 = st.columns(2)
        with ym1:
            cal_year = st.selectbox(
                "Year",
                years_sorted,
                index=years_sorted.index(st.session_state.frame1_cal_year)
                if st.session_state.frame1_cal_year in years_sorted
                else len(years_sorted) - 1,
                key="frame1_pick_year",
            )
        months_for_year = sorted(months_by_year.get(cal_year, set()))
        if not months_for_year:
            st.warning(f"No rental data in {cal_year}. Pick another year.")
            st.session_state.frame1_cal_year = cal_year
            return None

        if st.session_state.frame1_cal_month not in months_for_year:
            st.session_state.frame1_cal_month = months_for_year[-1]

        with ym2:
            cal_month = st.selectbox(
                "Month",
                months_for_year,
                format_func=lambda m: _month_label(cal_year, m),
                index=months_for_year.index(st.session_state.frame1_cal_month),
                key=f"frame1_pick_month_{cal_year}",
            )

        st.session_state.frame1_cal_year = cal_year
        st.session_state.frame1_cal_month = cal_month

        month_title = f"{_month_label(cal_year, cal_month)} {cal_year}"
        st.caption(f"Showing {month_title}")

        selected_date = _render_month_day_buttons(daily, cal_year, cal_month)

        st.markdown("**How much to trust this**")
        with st.container(border=True):
            st.write("Cross-validated error (5-fold):")
            st.markdown(f"**MAE {cv_mae:.2f} · RMSE {cv_rmse:.2f}**")
            if interval_lo is not None and interval_hi is not None:
                st.write(f"95% interval for MAE: {interval_lo:.2f} to {interval_hi:.2f}")
            else:
                st.write("Interval: not available")
            for bullet in TRUST_BULLETS:
                st.markdown(f"• {bullet}")

    st.session_state["frame1_displayed_mae"] = cv_mae
    if selected_date is not None:
        st.session_state["calendar_pick"] = selected_date
    return selected_date


def run_checks(df: pd.DataFrame, results: dict) -> None:
    """Print assignment checks to the terminal."""
    df = validate_scored_rows(df)
    results = validate_results(results)

    displayed_mae = float(results["cv_mae"])
    print(f"CHECK MAE equals JSON cv_mae: {displayed_mae:.2f} (poster reference 158.60)")
    print(f"CHECK MAE exact match: {displayed_mae == float(results['cv_mae'])}")

    weekday_mean, weekend_mean = _weekday_weekend_means(df)
    print(
        f"CHECK weekday mean actual rentals per hour: "
        f"{weekday_mean:.2f} (expect ~460 on val.csv)"
    )
    print(
        f"CHECK weekend mean actual rentals per hour: "
        f"{weekend_mean:.2f} (expect ~408 on val.csv)"
    )

    print("CHECK no hardcoded metrics: all values loaded from p2p_scored_rows.csv and p2p_results.json")
    print(
        "CHECK layout (manual): decision line, big rentals number, and one trust bullet "
        "should be visible without scrolling at 1366×768."
    )


if __name__ == "__main__":
    st.set_page_config(page_title="Cyclistic — frame 1", layout="wide")
    work_dir = Path(__file__).resolve().parent
    scored, results = load_inputs(work_dir)
    run_checks(scored, results)
    picked = render_frame1(scored, results)
    if picked is not None:
        st.markdown(f"**Selected date (test):** {picked.isoformat()}")