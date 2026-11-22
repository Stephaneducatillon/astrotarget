"""Thème sombre type écran de télémétrie, partagé par tous les graphiques."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

BG = "#0b0c0e"
PANEL = "#121418"
GRID = "#22262c"
AXIS = "#3a3f47"
TEXT = "#d8dadf"
MUTED = "#8a9099"
ACCENT = "#2a9fd6"

FONT = "Roboto, 'Segoe UI', system-ui, -apple-system, sans-serif"

TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(family=FONT, color=TEXT, size=12),
        colorway=["#2a9fd6", "#ff8000", "#e8002d", "#27f4d2", "#9b59b6", "#f1c40f"],
        xaxis=dict(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS, tickcolor=AXIS,
                   showspikes=False),
        yaxis=dict(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS, tickcolor=AXIS),
        hoverlabel=dict(bgcolor="#1c1f24", bordercolor=AXIS, font=dict(color=TEXT, family=FONT)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT)),
        margin=dict(l=52, r=12, t=28, b=36),
        separators=", ",  # décimales à la française
    )
)
pio.templates["telemetrie"] = TEMPLATE

GRAPH_CONFIG = {
    "displaylogo": False,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toImage"],
    "locale": "fr",
}


def empty_figure(message: str = "", height: int = 300) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="telemetrie", height=height,
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        annotations=[dict(text=message, showarrow=False, font=dict(color=MUTED, size=14),
                          xref="paper", yref="paper", x=0.5, y=0.5)] if message else [],
    )
    return fig
