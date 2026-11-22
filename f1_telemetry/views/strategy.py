"""Onglet Stratégie (F5) : frise des relais et arrêts, positions tour par tour."""
from __future__ import annotations

import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from analysis.strategy import driver_order, pit_stops, positions, stints
from data.colors import COMPOUND_LABELS, compound_color, luminance

from .common import get_session, notice
from .theme import GRAPH_CONFIG, MUTED, empty_figure


def layout() -> html.Div:
    return html.Div([
        html.Div(id="strat-notice"),
        dcc.Graph(id="strat-stints", config=GRAPH_CONFIG, figure=empty_figure("", 420)),
        dcc.Graph(id="strat-positions", config=GRAPH_CONFIG, figure=empty_figure("", 460), className="mt-3"),
    ])


def stints_figure(data, order, highlight) -> go.Figure:
    st = stints(data.laps)
    stops = pit_stops(data.laps)
    fig = go.Figure()
    seen = set()
    for comp in st["Compound"].unique():
        g = st[st["Compound"] == comp]
        color = compound_color(comp)
        text_color = "#111" if luminance(color) > 0.5 else "#fff"
        fig.add_trace(go.Bar(
            y=g["Driver"], x=g["Laps"], base=g["StartLap"] - 1, orientation="h",
            marker=dict(color=color, line=dict(color="#0b0c0e", width=2)),
            name=COMPOUND_LABELS.get(comp, comp), text=g["Laps"].astype(str),
            textposition="inside", insidetextanchor="middle", textfont=dict(color=text_color, size=11),
            customdata=g[["Stint", "StartLap", "EndLap", "TyreLifeStart"]].to_numpy(),
            hovertemplate="<b>%{y}</b> relais %{customdata[0]}<br>Tours %{customdata[1]}–%{customdata[2]}"
                          f"<br>{COMPOUND_LABELS.get(comp, comp)}<extra></extra>",
            showlegend=comp not in seen,
        ))
        seen.add(comp)
    if not stops.empty:
        fig.add_trace(go.Scatter(
            y=stops["Driver"], x=stops["Lap"], mode="markers", name="Arrêt",
            marker=dict(symbol="line-ns", size=22, line=dict(color="#ffffff", width=2)),
            hovertemplate="<b>%{y}</b> arrêt au tour %{x}<extra></extra>",
        ))
    labels = [f"<b>{d}</b>" if d in highlight else d for d in order]
    n_laps = int(data.laps["LapNumber"].max())
    fig.update_layout(
        template="telemetrie", barmode="overlay", height=max(260, 28 * len(order) + 80),
        yaxis=dict(categoryorder="array", categoryarray=order[::-1], tickvals=order, ticktext=labels,
                   fixedrange=True),
        xaxis=dict(title="Tour", range=[0, n_laps + 0.5], dtick=5 if n_laps > 25 else 1),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
        margin=dict(l=56, r=10, t=36, b=40), bargap=0.25, uirevision="stints",
    )
    return fig


def positions_figure(data, order, highlight) -> go.Figure:
    pos = positions(data.laps)
    fig = go.Figure()
    if pos.empty:
        return empty_figure("Positions indisponibles pour cette session.", 460)
    for code in order:
        if code not in pos:
            continue
        info = data.driver_info(code)
        hl = not highlight or code in highlight
        s = pos[code].dropna()
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, mode="lines", name=code,
            line=dict(color=info["color"], width=3 if hl else 1.2, dash=info.get("dash", "solid")),
            opacity=1.0 if hl else 0.35,
            hovertemplate=f"<b>{code}</b> tour %{{x}} : P%{{y}}<extra></extra>",
        ))
        if len(s):
            fig.add_annotation(x=s.index[-1], y=s.values[-1], text=code, showarrow=False, xanchor="left",
                               xshift=4, font=dict(size=10, color=info["color"] if hl else MUTED))
    n = len(order)
    fig.update_layout(
        template="telemetrie", height=max(360, 22 * n + 100), showlegend=False, hovermode="closest",
        yaxis=dict(title="Position", autorange="reversed", dtick=1, range=[n + 0.5, 0.5]),
        xaxis=dict(title="Tour"), margin=dict(l=56, r=40, t=20, b=40), uirevision="positions",
    )
    return fig


def register(app) -> None:
    @app.callback(
        Output("strat-stints", "figure"), Output("strat-positions", "figure"), Output("strat-notice", "children"),
        Input("session-key", "data"), Input("f-drivers", "value"),
    )
    def update(key, drivers):
        if not key:
            return empty_figure("", 420), empty_figure("", 460), None
        data = get_session(key)
        order = driver_order(data)
        highlight = set(drivers or [])
        info = None
        if not data.is_race_like:
            info = notice("La stratégie prend tout son sens en course ou en sprint ; "
                          "pour cette session, la frise montre les trains de pneus utilisés.")
        return stints_figure(data, order, highlight), positions_figure(data, order, highlight), info
