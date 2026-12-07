"""
Cyclistic dashboard — one frame on screen at a time.

Run: .venv/bin/python make_dashboard.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from frame1_first_view import render_frame1
from frame2_pick_a_day import render_frame2
from frame3_recommendation import render_frame3
from frame4_crew_sheet import render_frame4

WORK_DIR = Path(__file__).resolve().parent

CSV_COLUMNS = ("hour_start", "rentals", "predicted", "lag_24h", "season")
JSON_KEYS = ("cv_mae", "cv_rmse", "cv_mae_interval")


def p2p_file_versions(work_dir: Path) -> tuple[float, float]:
    csv_p = work_dir / "p2p_scored_rows.csv"
    json_p = work_dir / "p2p_results.json"
    return (csv_p.stat().st_mtime, json_p.stat().st_mtime)


@st.cache_data(show_spinner=False)
def load_data(
    csv_path: str,
    json_path: str,
    p2p_versions: tuple[float, float],
) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(csv_path)
    missing_cols = [c for c in CSV_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"p2p_scored_rows.csv missing columns {missing_cols}. Found: {list(df.columns)}"
        )
    df = df.copy()
    df["hour_start"] = pd.to_datetime(df["hour_start"])
    df = df.sort_values("hour_start")

    with open(json_path, encoding="utf-8") as f:
        results = json.load(f)
    missing_keys = [k for k in JSON_KEYS if k not in results]
    if missing_keys:
        raise ValueError(
            f"p2p_results.json missing keys {missing_keys}. "
            f"Found top-level keys: {sorted(results.keys())}"
        )
    interval = results["cv_mae_interval"]
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        raise ValueError(f"cv_mae_interval must be a two-element list; found {interval!r}")
    return df, results


def _init_session_state(dmax: date) -> None:
    if "selected_date" not in st.session_state:
        st.session_state.selected_date = dmax
    if "active_frame" not in st.session_state:
        st.session_state.active_frame = 1
    if "frame3_summary" not in st.session_state:
        st.session_state.frame3_summary = None


def _summary_for_frame4(frame3: dict) -> dict | None:
    total = frame3.get("day_total_forecast")
    if total is None or (isinstance(total, float) and pd.isna(total)):
        return None
    out = dict(frame3)
    out["day_total_forecast"] = int(round(float(total)))
    return out


def _go_to_frame(number: int) -> None:
    st.session_state.active_frame = number
    st.rerun()


def _back_to_calendar() -> None:
    st.session_state.active_frame = 1
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="Cyclistic system forecast", layout="wide")

    try:
        df, results = load_data(
            str(WORK_DIR / "p2p_scored_rows.csv"),
            str(WORK_DIR / "p2p_results.json"),
            p2p_file_versions(WORK_DIR),
        )
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    dmin = df["hour_start"].dt.date.min()
    dmax = df["hour_start"].dt.date.max()
    _init_session_state(dmax)
    if st.session_state.selected_date < dmin or st.session_state.selected_date > dmax:
        st.session_state.selected_date = dmax

    active = st.session_state.active_frame
    selected = st.session_state.selected_date

    if active > 1:
        nav_back, nav_step = st.columns(2)
        with nav_back:
            if st.button("← Back to calendar (frame 1)", key="nav_back_to_frame1"):
                _back_to_calendar()
        with nav_step:
            if active == 3 and st.button("← Back to hourly view (frame 2)", key="nav_back_to_frame2"):
                _go_to_frame(2)
            elif active == 4 and st.button(
                "← Back to recommendation (frame 3)", key="nav_back_to_frame3"
            ):
                _go_to_frame(3)

    if active == 1:
        clicked = render_frame1(df, results)
        if clicked is None:
            clicked = st.session_state.pop("calendar_pick", None)
        else:
            st.session_state.pop("calendar_pick", None)
        if clicked is not None:
            if clicked != st.session_state.selected_date:
                st.session_state.frame3_summary = None
            st.session_state.selected_date = clicked
            _go_to_frame(2)

    elif active == 2:
        render_frame2(df, results, selected)
        if st.button("Continue to recommendation (frame 3) →", key="nav_to_frame3"):
            _go_to_frame(3)

    elif active == 3:
        st.session_state.frame3_summary = None
        summary = render_frame3(df, results, selected)
        st.session_state.frame3_summary = summary
        if st.button("Open crew sheet (frame 4) →", key="nav_to_frame4"):
            _go_to_frame(4)

    elif active == 4:
        summary = st.session_state.frame3_summary
        if summary is None:
            st.error("Not available")
        else:
            crew = _summary_for_frame4(summary)
            if crew is None:
                st.error("Not available")
            else:
                render_frame4(crew)

    else:
        st.session_state.active_frame = 1
        st.rerun()


if __name__ == "__main__":
    main()