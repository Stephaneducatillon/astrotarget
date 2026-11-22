"""Onglet Comparaison : courbes à distance égale, écart cumulé, tracé par mini-secteur (F2, F3).

Le curseur (survol des courbes ou du tracé, toucher, curseur glissant) est géré
côté navigateur (assets/telemetry.js) pour un survol sans décalage visible.
"""
from __future__ import annotations

import numpy as np
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import ALL, Input, Output, State, dcc, html, no_update
from plotly.subplots import make_subplots

import config
from analysis.telemetry import compare_laps, format_laptime, lap_options, rotate
from data.model import DataUnavailableError

from .common import get_session, notice
from .theme import GRAPH_CONFIG, MUTED, TEXT, empty_figure

ROWS = [
    ("Speed", "Vitesse (km/h)", 0.30),
    ("Throttle", "Accél. (%)", 0.14),
    ("Brake", "Frein", 0.08),
    ("Gear", "Rapport", 0.14),
    ("Delta", "Écart (s)", 0.24),
]


def layout() -> html.Div:
    slots = []
    for i in range(config.MAX_COMPARED_DRIVERS):
        slots.append(dbc.Col(html.Div([
            html.Span(id={"type": "lap-label", "index": i}, className="lap-label"),
            dcc.Dropdown(id={"type": "lap-select", "index": i}, placeholder="Meilleur tour",
                         clearable=True, searchable=False, className="lap-dropdown"),
        ], id={"type": "lap-slot", "index": i}, style={"display": "none"}), xs=12, md=4))

    track_col = dbc.Col([
        dcc.Graph(id="cmp-track", config={**GRAPH_CONFIG, "displayModeBar": False},
                  figure=empty_figure("", 360), className="track-graph"),
        html.Div([
            html.Div(id="cursor-label", className="cursor-label"),
            dcc.Slider(id="cmp-slider", min=0, max=1000, step=1, value=0, marks=None,
                       updatemode="drag", tooltip=None, className="cmp-slider"),
        ], className="slider-box"),
        html.Div(id="readout", className="readout"),
        html.Div(id="cmp-legend", className="minisector-legend"),
    ], xs=12, lg=5, className="order-1 order-lg-2 track-col")

    charts_col = dbc.Col([
        dcc.Graph(id="cmp-charts", config=GRAPH_CONFIG, figure=empty_figure("", 640),
                  className="charts-graph"),
    ], xs=12, lg=7, className="order-2 order-lg-1")

    return html.Div([
        html.Div(id="cmp-notice"),
        dbc.Row(slots, className="g-2 mb-2"),
        html.Div(id="cmp-summary", className="cmp-summary mb-2"),
        dbc.Row([charts_col, track_col], className="g-3"),
        dcc.Store(id="cmp-data"),
        dcc.Store(id="cmp-cursor-sink"),
    ])


def _selected(drivers):
    return list(drivers or [])[: config.MAX_COMPARED_DRIVERS]


# ----------------------------------------------------------------------------- figures
def charts_figure(comp: dict, data) -> go.Figure:
    fig = make_subplots(rows=len(ROWS), cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        row_heights=[r[2] for r in ROWS])
    grid = comp["distance"]
    for trace, delta in zip(comp["traces"], comp["deltas"]):
        info = data.driver_info(trace.driver)
        line = dict(color=info["color"], width=1.6, dash=info.get("dash", "solid"))
        series = {**trace.channels, "Delta": delta}
        for row, (chan, _, _) in enumerate(ROWS, start=1):
            y = series[chan]
            fig.add_trace(go.Scattergl(
                x=grid, y=np.round(y, 3), mode="lines", line=line, name=f"{trace.driver} T{trace.lap}",
                legendgroup=trace.driver, showlegend=row == 1, hoverinfo="none",
                line_shape="hv" if chan in ("Gear", "Brake") else "linear",
            ), row=row, col=1)
    # virages
    corners = data.meta.get("corners") or []
    length = comp["length"]
    track_len = data.meta.get("track_length") or length
    for c in corners:
        d = c.get("distance")
        if d is None:
            continue
        x = d * length / track_len
        fig.add_vline(x=x, line=dict(color="#2b3038", width=1, dash="dot"))
        fig.add_annotation(x=x, y=1.0, yref="paper", text=f"{c['number']}{c.get('letter', '')}",
                           showarrow=False, font=dict(size=9, color=MUTED), yanchor="bottom")
    for row, (_, label, _) in enumerate(ROWS, start=1):
        fig.update_yaxes(title_text=label, title_font=dict(size=10, color=MUTED), row=row, col=1,
                         fixedrange=True)
    fig.update_yaxes(range=[-5, 105], row=2, col=1)
    fig.update_yaxes(range=[-0.1, 1.1], tickvals=[0, 1], ticktext=["", "On"], row=3, col=1)
    fig.update_yaxes(range=[0.5, 8.5], tickvals=[2, 4, 6, 8], row=4, col=1)
    fig.update_xaxes(title_text="Distance dans le tour (m)", row=len(ROWS), col=1)
    fig.update_xaxes(showspikes=False)
    fig.add_hline(y=0, line=dict(color="#555", width=1), row=len(ROWS), col=1)
    fig.update_layout(template="telemetrie", height=680, hovermode="x", dragmode="zoom",
                      legend=dict(orientation="h", y=1.04, x=0, yanchor="bottom"),
                      margin=dict(l=56, r=10, t=40, b=40), uirevision="cmp")
    return fig


def track_figure(comp: dict, data) -> tuple[go.Figure, dict]:
    ref = comp["traces"][0]
    x, y = rotate(ref.channels["X"], ref.channels["Y"], data.meta.get("rotation", 0.0))
    mini = comp["minisectors"]
    seg = mini["segment_of_point"]
    fig = go.Figure()
    # fond du tracé
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="#2a2e35", width=12),
                             hoverinfo="skip", showlegend=False))
    for i, trace in enumerate(comp["traces"]):
        info = data.driver_info(trace.driver)
        mask = mini["fastest"][seg] == i
        # prolonge chaque morceau d'un point pour éviter les trous
        mask = mask | np.r_[False, mask[:-1]]
        xs = np.where(mask, x, np.nan)
        ys = np.where(mask, y, np.nan)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=info["color"], width=6),
                                 name=trace.driver, hoverinfo="skip", connectgaps=False))
    # couche invisible pour le survol / toucher : customdata = distance
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", marker=dict(size=14, opacity=0),
                             customdata=np.round(comp["distance"], 1), hoverinfo="none",
                             showlegend=False))
    # virages
    corners = data.meta.get("corners") or []
    if corners:
        cx, cy = rotate(np.array([c["x"] for c in corners]), np.array([c["y"] for c in corners]),
                        data.meta.get("rotation", 0.0))
        fig.add_trace(go.Scatter(x=cx, y=cy, mode="text", text=[f"{c['number']}{c.get('letter', '')}" for c in corners],
                                 textfont=dict(size=9, color=MUTED), hoverinfo="skip", showlegend=False))
    # repère du curseur (dernière trace, déplacée par le navigateur)
    fig.add_trace(go.Scatter(x=[x[0]], y=[y[0]], mode="markers",
                             marker=dict(size=13, color="#ffffff", line=dict(color="#000", width=2)),
                             hoverinfo="skip", showlegend=False))
    fig.update_layout(
        template="telemetrie", height=360, margin=dict(l=4, r=4, t=4, b=4), hovermode="closest",
        xaxis=dict(visible=False, scaleanchor="y", scaleratio=1), yaxis=dict(visible=False),
        legend=dict(orientation="h", x=0, y=0, yanchor="bottom", bgcolor="rgba(0,0,0,0.4)"),
        dragmode=False, uirevision="track",
    )
    meta = {"marker_index": len(fig.data) - 1, "x": np.round(x, 1).tolist(), "y": np.round(y, 1).tolist()}
    return fig, meta


def client_payload(comp: dict, data, track_meta: dict) -> dict:
    """Données envoyées au navigateur pour le curseur (lecture au point)."""
    drivers = []
    for trace, delta in zip(comp["traces"], comp["deltas"]):
        info = data.driver_info(trace.driver)
        ch = trace.channels
        drivers.append({
            "code": trace.driver, "color": info["color"], "lap": trace.lap,
            "speed": np.round(ch["Speed"], 0).astype(int).tolist(),
            "throttle": np.round(ch["Throttle"], 0).astype(int).tolist(),
            "brake": ch["Brake"].astype(int).tolist(),
            "gear": ch["Gear"].astype(int).tolist(),
            "drs": ch["DRS"].astype(int).tolist(),
            "delta": np.round(delta, 3).tolist(),
        })
    return {"distance": np.round(comp["distance"], 1).tolist(), "drivers": drivers, **track_meta}


def summary(comp: dict, data):
    ref = comp["traces"][0]
    items = []
    for trace, delta in zip(comp["traces"], comp["deltas"]):
        info = data.driver_info(trace.driver)
        gap = "référence" if trace is ref else f"{trace.lap_time - ref.lap_time:+.3f} s"
        wx = _lap_weather(data, trace.driver, trace.lap)
        items.append(html.Div([
            html.Span("", className="swatch", style={"background": info["color"]}),
            html.B(trace.driver), f" tour {trace.lap} · ", html.Span(format_laptime(trace.lap_time), className="mono"),
            html.Span(f" ({gap})", className="text-muted"),
            html.Span(wx, className="text-muted small ms-1"),
        ], className="summary-item"))
    # où le temps a été perdu : mini-secteurs gagnés
    mini = comp["minisectors"]
    wins = [int((mini["fastest"] == i).sum()) for i in range(len(comp["traces"]))]
    txt = " · ".join(f"{t.driver} {w}" for t, w in zip(comp["traces"], wins))
    items.append(html.Div(f"Mini-secteurs les plus rapides : {txt}", className="text-muted small"))
    return items


def _lap_weather(data, driver, lap) -> str:
    w = data.weather
    if w is None or w.empty:
        return ""
    row = data.laps[(data.laps["Driver"] == driver) & (data.laps["LapNumber"] == lap)]
    if row.empty or not np.isfinite(row["LapStart"].iloc[0]):
        return ""
    i = int(np.argmin(np.abs(w["Time"].to_numpy(float) - float(row["LapStart"].iloc[0]))))
    r = w.iloc[i]
    rain = " · pluie" if bool(r["Rainfall"]) else ""
    return f"· piste {r['TrackTemp']:.0f} °C, air {r['AirTemp']:.0f} °C{rain}"


# ----------------------------------------------------------------------------- callbacks
def register(app) -> None:
    n = config.MAX_COMPARED_DRIVERS

    @app.callback(
        Output({"type": "lap-select", "index": ALL}, "options"),
        Output({"type": "lap-select", "index": ALL}, "value"),
        Output({"type": "lap-slot", "index": ALL}, "style"),
        Output({"type": "lap-label", "index": ALL}, "children"),
        Input("f-drivers", "value"), Input("session-key", "data"),
    )
    def lap_selectors(drivers, key):
        sel = _selected(drivers) if key else []
        data = get_session(key) if key else None
        opts, styles, labels = [], [], []
        for i in range(n):
            if i < len(sel):
                info = data.driver_info(sel[i])
                opts.append(lap_options(data, sel[i]))
                styles.append({"display": "block"})
                labels.append(html.Span([html.Span("", className="swatch", style={"background": info["color"]}),
                                         f"{sel[i]} — tour"]))
            else:
                opts.append([])
                styles.append({"display": "none"})
                labels.append("")
        return opts, [None] * n, styles, labels

    @app.callback(
        Output("cmp-charts", "figure"), Output("cmp-track", "figure"), Output("cmp-data", "data"),
        Output("cmp-slider", "max"), Output("cmp-notice", "children"), Output("cmp-summary", "children"),
        Output("cmp-legend", "children"),
        Input({"type": "lap-select", "index": ALL}, "value"),
        State("f-drivers", "value"), State("session-key", "data"),
    )
    def compare(laps, drivers, key):
        if not key:
            return (empty_figure("", 640), empty_figure("", 360), None, 1000, None, None, None)
        sel = _selected(drivers)
        if not sel:
            msg = "Choisissez 1 à 3 pilotes dans les filtres pour comparer leurs tours."
            return (empty_figure(msg, 640), empty_figure("", 360), None, 1000, notice(msg), None, None)
        data = get_session(key)
        try:
            comp = compare_laps(data, [(d, laps[i] if i < len(laps) else None) for i, d in enumerate(sel)])
        except DataUnavailableError as exc:
            return (empty_figure(str(exc), 640), empty_figure("", 360), None, 1000,
                    notice(str(exc), "warning"), None, None)
        warn = []
        if comp["warnings"]:
            warn.append(notice(" ".join(comp["warnings"]), "warning"))
        if len(drivers or []) > n:
            warn.append(notice(f"Comparaison limitée aux {n} premiers pilotes sélectionnés.", "secondary"))
        track, tmeta = track_figure(comp, data)
        legend = html.Span("Tracé coloré par le pilote le plus rapide sur chaque mini-secteur.",
                           className="text-muted small")
        return (charts_figure(comp, data), track, client_payload(comp, data, tmeta),
                float(comp["length"]), warn or None, summary(comp, data), legend)

    # Curseur : entièrement côté navigateur (assets/telemetry.js)
    app.clientside_callback(
        "function(h1, h2, c1, c2, s, data) { return window.dash_clientside.f1.cursor(h1, h2, c1, c2, s, data); }",
        Output("cmp-slider", "value"), Output("cursor-label", "children"),
        Input("cmp-charts", "hoverData"), Input("cmp-track", "hoverData"),
        Input("cmp-charts", "clickData"), Input("cmp-track", "clickData"),
        Input("cmp-slider", "value"), Input("cmp-data", "data"),
    )
