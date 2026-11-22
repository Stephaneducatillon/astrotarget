"""Onglet Replay (F10, bonus) : voitures en points colorés, lecture ×1 à ×20, mouvement lissé."""
from __future__ import annotations

import numpy as np
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html, no_update

from analysis.strategy import driver_order
from analysis.telemetry import rotate

from .common import get_session
from .theme import GRAPH_CONFIG, MUTED, empty_figure

SAMPLE_DT = 1.0  # s ; le navigateur interpole entre deux mesures


def layout() -> html.Div:
    return html.Div([
        dbc.Row([
            dbc.Col(dbc.Button("▶ Lecture", id="replay-play", color="primary", size="sm", className="me-2"), width="auto"),
            dbc.Col(dcc.Dropdown(id="replay-speed", options=[{"label": f"×{s}", "value": s} for s in (1, 2, 5, 10, 20)],
                                 value=5, clearable=False, searchable=False, style={"width": "90px"}), width="auto"),
            dbc.Col(html.Span(id="replay-clock", className="mono replay-clock"), width="auto"),
        ], className="g-2 align-items-center mb-2"),
        dcc.Input(id="replay-time", type="range", min=0, max=1, step=1, value=0, className="replay-range w-100"),
        dcc.Loading(dcc.Graph(id="replay-graph", config={**GRAPH_CONFIG, "displayModeBar": False},
                              figure=empty_figure("Ouvrez l'onglet pour préparer le replay.", 520))),
        dcc.Store(id="replay-data"),
        dcc.Store(id="replay-sink"),
    ])


def build_replay(data) -> tuple[go.Figure, dict]:
    tel = data.telemetry
    order = [d for d in driver_order(data) if (tel["Driver"] == d).any()]
    if not order:
        return empty_figure("Pas de positions disponibles pour le replay.", 520), None
    t0 = float(tel["SessionTime"].min())
    t1 = float(tel["SessionTime"].max())
    grid = np.arange(t0, t1 + SAMPLE_DT, SAMPLE_DT)
    rot = data.meta.get("rotation", 0.0)
    drivers = []
    for code in order:
        g = tel[tel["Driver"] == code].sort_values("SessionTime").drop_duplicates("SessionTime")
        st = g["SessionTime"].to_numpy(float)
        x, y = rotate(g["X"].to_numpy(float), g["Y"].to_numpy(float), rot)
        xi, yi = np.interp(grid, st, x), np.interp(grid, st, y)
        outside = (grid < st[0]) | (grid > st[-1])  # pas encore parti / abandon
        xi[outside], yi[outside] = np.nan, np.nan
        drivers.append({"code": code, "x": [None if np.isnan(v) else round(float(v), 1) for v in xi],
                        "y": [None if np.isnan(v) else round(float(v), 1) for v in yi]})
    # tracé de fond : meilleur tour du premier pilote
    ref_code = order[0]
    ref_laps = data.laps[(data.laps["Driver"] == ref_code) & data.laps["LapTime"].notna()]
    ref_lap = int(ref_laps.loc[ref_laps["LapTime"].idxmin(), "LapNumber"]) if not ref_laps.empty else 1
    ref = data.lap_telemetry(ref_code, ref_lap)
    tx, ty = rotate(ref["X"].to_numpy(float), ref["Y"].to_numpy(float), rot)

    leader_laps = data.laps[data.laps["Driver"] == ref_code].sort_values("LapNumber")
    lap_starts = [float(v) for v in leader_laps["LapStart"].dropna()]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines", line=dict(color="#2a2e35", width=10),
                             hoverinfo="skip", showlegend=False))
    colors = [data.driver_color(d["code"]) for d in drivers]
    fig.add_trace(go.Scatter(
        x=[d["x"][0] for d in drivers], y=[d["y"][0] for d in drivers], mode="markers+text",
        marker=dict(size=14, color=colors, line=dict(color="#000", width=1.5)),
        text=[d["code"] for d in drivers], textposition="top center", textfont=dict(size=10, color="#ddd"),
        hoverinfo="skip", showlegend=False,
    ))
    fig.update_layout(template="telemetrie", height=520, margin=dict(l=4, r=4, t=4, b=4),
                      xaxis=dict(visible=False, scaleanchor="y", scaleratio=1), yaxis=dict(visible=False),
                      dragmode=False, uirevision="replay")
    payload = {"t0": t0, "t1": t1, "dt": SAMPLE_DT, "drivers": drivers, "cars_trace": 1,
               "lap_starts": lap_starts}
    return fig, payload


def register(app) -> None:
    @app.callback(
        Output("replay-graph", "figure"), Output("replay-data", "data"),
        Input("main-tabs", "active_tab"), Input("session-key", "data"),
        State("replay-data", "data"),
    )
    def prepare(tab, key, current):
        if current and key and current.get("key") == key:
            return no_update, no_update  # déjà prêt pour cette session
        if tab != "tab-replay" or not key:
            return empty_figure("Ouvrez l'onglet pour préparer le replay.", 520), None
        fig, payload = build_replay(get_session(key))
        if payload:
            payload["key"] = key
        return fig, payload

    app.clientside_callback(
        "function(data, speed) { return window.dash_clientside.f1.replayInit(data, speed); }",
        Output("replay-time", "max"),
        Input("replay-data", "data"), Input("replay-speed", "value"),
    )
