# Cyclistic system forecast

Streamlit dashboard for the bike allocation manager: **four frames**, one screen at a time. Click a calendar day (Frame 1) → click an hour on the chart (Frame 2) → click a bar on the busiest-hours chart (Frame 3) → crew sheet (Frame 4).

The model predicts **total system rentals per hour** (not stations or bikes).

## Data files (required in this folder)

- `p2p_scored_rows.csv` — columns: `hour_start`, `rentals`, `predicted`, `lag_24h`, `season`
- `p2p_results.json` — keys: `cv_mae`, `cv_rmse`, `cv_mae_interval`

Generate them from the trained model (when `model.joblib`, `val.csv`, and `metrics.csv` are present):

```bash
make p2p
```

## Run locally

One-time setup (if `.venv` is missing):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Start the dashboard:

```bash
.venv/bin/python make_dashboard.py
```

That refreshes p2p files if needed and opens the Streamlit app in your browser.

On frames 2–4 use **← Back to calendar (frame 1)** at the top to pick another day. Chart backgrounds follow Streamlit light/dark (white in light, black in dark).

## Deploy (Streamlit Community Cloud)

1. Push this folder to a **public** GitHub repo including both data files above.
2. At [share.streamlit.io](https://share.streamlit.io), connect the repo.
3. Set main file path to `app.py` and Python version 3.10+.
4. Deploy and share the public URL.

### Link test (signed out)

1. Open the public URL in a **private/incognito** window (or another device), signed out.
2. Confirm the page loads, CV MAE and limits appear at the top.
3. Click a calendar day (or use **Or pick a date**).
4. Scroll to **Print crew sheet**, click it, and **Download crew sheet**.
5. Open the downloaded `.html` offline and print with Ctrl+P.

## Project layout

| File | Role |
|------|------|
| `app.py` | Connects frames 1–4, session state, one date filter |
| `frame1_first_view.py` | Overview + calendar |
| `frame2_pick_a_day.py` | Hourly forecast vs same hour yesterday |
| `frame3_recommendation.py` | Busiest hours + hours to watch |
| `frame4_crew_sheet.py` | Offline printable crew sheet |
| `make_p2p_files.py` | Builds p2p CSV/JSON from the model |

## Adapter notes (`app.py` only)

- **Frame 3 → 4:** `day_total_forecast` may be a float; the app passes an `int` to Frame 4.
- **Date filter:** Calendar lives in Frame 1; **Or pick a date** in `app.py` writes the same `st.session_state.selected_date`.
- Frame function signatures were not changed.

## Final checks

On first load, `app.py` prints sample-day checks to the **terminal** where Streamlit is running. Manually verify:

- Three different days: Frames 2–4 and the crew sheet all use the same date.
- Only one filter (`selected_date`).
- Within ~60 seconds, a new reader sees the decision line, big total rentals, CV MAE, and at least one limit without scrolling.
- Every number on the page comes from the two data files (section titles and the decision sentence are fixed copy).# Team10Dashboard
