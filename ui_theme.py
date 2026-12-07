"""Match Streamlit light/dark: white or black page backgrounds and Plotly charts."""

from __future__ import annotations

from typing import Any

import streamlit as st


def is_dark_mode() -> bool:
    theme_type = st.context.theme.type
    if theme_type == "dark":
        return True
    if theme_type == "light":
        return False
    return False


def page_background() -> str:
    return "#000000" if is_dark_mode() else "#ffffff"


def primary_text() -> str:
    return "#fafafa" if is_dark_mode() else "#262730"


def muted_text() -> str:
    return "#a3a8b8" if is_dark_mode() else "#6e6e6e"


def card_title_text() -> str:
    return "#d1d5db" if is_dark_mode() else "#4a4a4a"


def plot_grid() -> str:
    return "#404040" if is_dark_mode() else "#e6e9ef"


def recommendation_box() -> tuple[str, str]:
    if is_dark_mode():
        return "#1a3a5c", "#e8f2fc"
    return "#e8f2fc", "#0c447c"


def plotly_layout_kwargs(
    *,
    height: int | None = None,
    margin: dict[str, int] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bg = page_background()
    fg = primary_text()
    grid = plot_grid()
    layout: dict[str, Any] = {
        "paper_bgcolor": bg,
        "plot_bgcolor": bg,
        "font": {"color": fg},
        "xaxis": {
            "gridcolor": grid,
            "linecolor": grid,
            "zerolinecolor": grid,
            "tickfont": {"color": fg},
            "title_font": {"color": fg},
        },
        "yaxis": {
            "gridcolor": grid,
            "linecolor": grid,
            "zerolinecolor": grid,
            "tickfont": {"color": fg},
            "title_font": {"color": fg},
        },
    }
    if height is not None:
        layout["height"] = height
    if margin is not None:
        layout["margin"] = margin
    if extra:
        for key, value in extra.items():
            if key in ("xaxis", "yaxis") and isinstance(value, dict):
                layout[key] = {**layout[key], **value}
            else:
                layout[key] = value
    return layout