"""
Frame 4 — printable night crew sheet (Streamlit preview + offline HTML).

Run: streamlit run frame4_crew_sheet.py
"""

from __future__ import annotations

import html
import sys
from datetime import date
from pathlib import Path

REQUIRED_KEYS = (
    "date",
    "busiest_hours",
    "finish_by",
    "day_total_forecast",
    "check_hours",
    "mae_per_hour_low",
    "mae_per_hour_high",
    "day_hours",
    "cv_mae",
    "cv_rmse",
)


def _validate_summary(summary: dict) -> dict:
    missing = [k for k in REQUIRED_KEYS if k not in summary]
    if missing:
        raise ValueError(
            f"summary dict missing keys: {missing}. Found keys: {sorted(summary.keys())}"
        )
    return summary


def _coerce_date(value: date | str) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _format_title_day(d: date) -> str:
    return f"{d.strftime('%A, %B')} {d.day}, {d.year}"


def _format_rentals_total(value: int | float) -> str:
    return f"{int(round(float(value))):,} rentals"


def _day_total_band(total: float, n_hours: int, mae_per_hour: float) -> str:
    n = max(int(n_hours), 1)
    mae = float(mae_per_hour)
    t = float(total)
    low = max(0.0, t - n * mae)
    high = t + n * mae
    return f"{int(round(low)):,}–{int(round(high)):,} rentals"


def _format_expected_total_best(summary: dict) -> str:
    return _day_total_band(
        float(summary["day_total_forecast"]),
        int(summary["day_hours"]),
        float(summary["mae_per_hour_low"]),
    )


def _format_expected_total_worst(summary: dict) -> str:
    return _day_total_band(
        float(summary["day_total_forecast"]),
        int(summary["day_hours"]),
        float(summary["mae_per_hour_high"]),
    )


def _format_mae_per_hour_range(summary: dict) -> str:
    lo = float(summary["mae_per_hour_low"])
    hi = float(summary["mae_per_hour_high"])
    return f"{lo:.2f}–{hi:.2f} rentals per hour"


def _format_busiest_hours(labels: list[str]) -> str:
    return ", ".join(str(x) for x in labels) if labels else "Not available"


def _format_check_hours(labels: list[str]) -> str:
    if not labels:
        return "None"
    return ", ".join(f"{str(h)} (check)" for h in labels)


def summary_display_values(summary: dict) -> dict[str, str]:
    """Human-readable values shown on the sheet (for checks)."""
    summary = _validate_summary(summary)
    d = _coerce_date(summary["date"])
    return {
        "title_day": _format_title_day(d),
        "busiest_hours": _format_busiest_hours(list(summary["busiest_hours"])),
        "finish_by": str(summary["finish_by"]),
        "expected_total_best": _format_expected_total_best(summary),
        "expected_total_worst": _format_expected_total_worst(summary),
        "typical_error_range": _format_mae_per_hour_range(summary),
        "hours_to_double_check": _format_check_hours(list(summary["check_hours"])),
        "cv_mae": f"{float(summary['cv_mae']):.2f}",
        "cv_rmse": f"{float(summary['cv_rmse']):.2f}",
    }


def build_crew_sheet_html(summary: dict, *, screen_dark: bool = False) -> str:
    summary = _validate_summary(summary)
    values = summary_display_values(summary)
    d = _coerce_date(summary["date"])

    if screen_dark:
        page_bg = "#000000"
        body_fg = "#fafafa"
        label_fg = "#a3a8b8"
        value_fg = "#ffffff"
        rule_fg = "#666666"
        footer_fg = "#a3a8b8"
        fine_fg = "#888888"
    else:
        page_bg = "#ffffff"
        body_fg = "#111111"
        label_fg = "#555555"
        value_fg = "#000000"
        rule_fg = "#333333"
        footer_fg = "#555555"
        fine_fg = "#666666"

    rows = (
        ("Busiest hours", values["busiest_hours"]),
        ("Finish rebalancing by", values["finish_by"]),
        ("Expected total (best case)", values["expected_total_best"]),
        ("Expected total (worst case)", values["expected_total_worst"]),
        ("Hours to double-check", values["hours_to_double_check"]),
    )
    row_html = "\n".join(
        f"""
        <div class="row">
          <div class="label">{html.escape(label)}</div>
          <div class="value">{html.escape(value)}</div>
        </div>"""
        for label, value in rows
    )

    footer_mae = html.escape(values["cv_mae"])
    footer_rmse = html.escape(values["cv_rmse"])
    title = html.escape(f"Night crew sheet: {values['title_day']}")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  @page {{
    size: letter portrait;
    margin: 0.75in;
  }}
  body {{
    font-family: Georgia, "Times New Roman", serif;
    color: {body_fg};
    background: {page_bg};
    font-size: 11pt;
    line-height: 1.35;
  }}
  .page {{
    max-width: 7in;
    margin: 0 auto;
    padding: 0.25in 0;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  h1 {{
    font-size: 16pt;
    font-weight: 700;
    margin-bottom: 6px;
  }}
  .rule {{
    border: none;
    border-top: 1px solid {rule_fg};
    margin: 10px 0 16px;
  }}
  .row {{
    margin-bottom: 14px;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  .label {{
    font-size: 9pt;
    color: {label_fg};
    text-transform: none;
    margin-bottom: 2px;
  }}
  .value {{
    font-size: 14pt;
    font-weight: 700;
    color: {value_fg};
  }}
  .footer {{
    color: {footer_fg};
    font-size: 9pt;
    margin-top: 8px;
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  .footer p {{ margin: 4px 0; }}
  .fine {{
    color: {fine_fg};
    font-size: 8pt;
    margin-top: 14px;
  }}
  @media print {{
    body {{ background: #fff; color: #111; }}
    .page {{
      max-width: none;
      padding: 0;
    }}
    .row, .footer, .fine, h1 {{
      page-break-inside: avoid;
      break-inside: avoid;
    }}
  }}
</style>
</head>
<body>
  <div class="page">
    <h1>Night crew sheet: {html.escape(values["title_day"])}</h1>
    <hr class="rule">
    {row_html}
    <hr class="rule">
    <div class="footer">
      <p>Whole-system hourly totals only, no station data.</p>
      <p>Tested Oct–May only, not summer.</p>
      <p>Typical error (per hour): {html.escape(values["typical_error_range"])}.</p>
      <p>A guide, not an order. CV MAE {footer_mae}, RMSE {footer_rmse}.</p>
    </div>
    <p class="fine">Forecast for a past date: what the model would have said the night before.</p>
  </div>
</body>
</html>"""


def render_frame4(summary: dict) -> None:
    import streamlit as st

    from ui_theme import is_dark_mode

    summary = _validate_summary(summary)
    preview_html = build_crew_sheet_html(summary, screen_dark=is_dark_mode())
    download_html = build_crew_sheet_html(summary, screen_dark=False)
    d = _coerce_date(summary["date"])
    file_name = f"crew_sheet_{d.isoformat()}.html"

    st.subheader("Night crew sheet preview")
    st.caption("Print with Ctrl+P after download. No internet required.")
    st.iframe(
        preview_html,
        width="stretch",
        height="content",
        alt="Night crew sheet preview",
    )
    st.download_button(
        label="Download crew sheet",
        data=download_html,
        file_name=file_name,
        mime="text/html",
    )


def example_summary() -> dict:
    """Example input matching frame 3 output shape."""
    return {
        "date": date(2023, 5, 31),
        "busiest_hours": ["4 PM", "5 PM", "6 PM"],
        "finish_by": "4 PM",
        "day_total_forecast": 12450,
        "check_hours": ["6 PM"],
        "mae_per_hour_low": 133.37,
        "mae_per_hour_high": 185.52,
        "day_hours": 24,
        "cv_mae": 158.6,
        "cv_rmse": 273.63,
    }


def run_checks(summary: dict, work_dir: Path) -> None:
    summary = _validate_summary(summary)
    displayed = summary_display_values(summary)
    html_text = build_crew_sheet_html(summary)

    example_path = work_dir / "crew_sheet_example.html"
    example_path.write_text(html_text, encoding="utf-8")
    print(f"CHECK saved offline example: {example_path}")

    print("CHECK input summary vs sheet values:")
    print(f"  date:                 {summary['date']!r}  ->  title includes {displayed['title_day']!r}")
    print(f"  busiest_hours:        {summary['busiest_hours']!r}  ->  {displayed['busiest_hours']!r}")
    print(f"  finish_by:            {summary['finish_by']!r}  ->  {displayed['finish_by']!r}")
    print(
        f"  day_total_forecast:   {summary['day_total_forecast']!r}  ->  "
        f"best {displayed['expected_total_best']!r}  worst {displayed['expected_total_worst']!r}"
    )
    print(
        f"  mae_per_hour:         {summary['mae_per_hour_low']}–{summary['mae_per_hour_high']}  "
        f"->  {displayed['typical_error_range']!r}"
    )
    print(f"  check_hours:          {summary['check_hours']!r}  ->  {displayed['hours_to_double_check']!r}")
    print(f"  cv_mae:               {summary['cv_mae']!r}  ->  footer MAE {displayed['cv_mae']!r}")
    print(f"  cv_rmse:              {summary['cv_rmse']!r}  ->  footer RMSE {displayed['cv_rmse']!r}")

    for token in (
        displayed["busiest_hours"],
        displayed["finish_by"],
        displayed["expected_total_best"],
        displayed["expected_total_worst"],
        displayed["typical_error_range"],
        displayed["hours_to_double_check"],
        f"CV MAE {displayed['cv_mae']}, RMSE {displayed['cv_rmse']}.",
    ):
        if token not in html_text:
            print(f"CHECK WARNING: sheet HTML missing expected fragment: {token!r}")
            break
    else:
        print("CHECK every displayed value appears in the HTML.")


if __name__ == "__main__":
    import streamlit as st

    st.set_page_config(page_title="Cyclistic — frame 4", layout="wide")
    work_dir = Path(__file__).resolve().parent
    summary = example_summary()
    try:
        run_checks(summary, work_dir)
    except Exception as exc:
        print(f"CHECK failed: {exc}", file=sys.stderr)
    render_frame4(summary)