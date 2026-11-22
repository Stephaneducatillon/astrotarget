"""Onglet Rythme (F4) : temps au tour colorés par pneu, tours faussés masqués, moyenne par relais."""
from __future__ import annotations

import numpy as np
import pandas as pd
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from analysis.pace import DEFAULT_HIDDEN, HIDE_OPTIONS, pace_laps, stint_summary
from analysis.strategy import driver_order
from analysis.telemetry import format_laptime
from data.colors import COMPOUND_LABELS, compound_color

from .common import get_session, notice
from .theme import GRAPH_CONFIG, MUTED, empty_figure


def layout() -> html.Div:
    return html.Div([
        dbc.Row([
            dbc.Col([
                dbc.Label("Masquer", className="filter-label"),
                dbc.Checklist(id="pace-hide", options=[{"label": v, "value": k} for k, v in HIDE_OPTIONS.items()],
                              value=list(DEFAULT_HIDDEN), inline=True, switch=True, className="pace-hide"),
            ], xs=12),
        ], className="mb-2"),
        html.Div(id="pace-notice"),
        dcc.Graph(id="pace-graph", config=GRAPH_CONFIG, figure=empty_figure("", 460)),
        dbc.Row([
            dbc.Col(dcc.Graph(id="pace-box", config=GRAPH_CONFIG, figure=empty_figure("", 320)), xs=12, lg=5),
            dbc.Col(html.Div(id="pace-table", className="table-wrap"), xs=12, lg=7),
        ], className="g-3 mt-1"),
    ])


def pace_figure(data, df, summary, drivers) -> go.Figure:
    fig = go.Figure()
    for code in drivers:
        g = df[df["Driver"] == code].sort_values("LapNumber")
        if g.empty:
            continue
        # coupe la ligne là où des tours sont masqués (pas de liaison trompeuse)
        g = g.set_index("LapNumber").reindex(range(int(g["LapNumber"].min()), int(g["LapNumber"].max()) + 1))
        g = g.rename_axis("LapNumber").reset_index()
        info = data.driver_info(code)
        fig.add_trace(go.Scatter(
            x=g["LapNumber"], y=g["LapTime"], mode="lines+markers", name=code, legendgroup=code,
            line=dict(color=info["color"], width=1.2, dash=info.get("dash", "solid")),
            connectgaps=False,
            marker=dict(color=[compound_color(c) for c in g["Compound"]], size=8,
                        line=dict(color=info["color"], width=1.5)),
            customdata=np.stack([g["Compound"].map(lambda c: COMPOUND_LABELS.get(c, c)).fillna(""),
                                 g["TyreLife"].fillna(0).astype(int),
                                 g["LapTime"].map(lambda v: format_laptime(v) if pd.notna(v) else "")], axis=1),
            hovertemplate=f"<b>{code}</b> tour %{{x}}<br>%{{customdata[2]}}<br>"
                          "%{customdata[0]} (%{customdata[1]} tours)<extra></extra>",
        ))
        for s in summary[summary["Driver"] == code].itertuples(index=False):
            fig.add_trace(go.Scatter(
                x=[s.StartLap - 0.3, s.EndLap + 0.3], y=[s.Mean, s.Mean], mode="lines",
                line=dict(color=info["color"], width=3), opacity=0.55, legendgroup=code, showlegend=False,
                hovertemplate=f"<b>{code}</b> relais {s.Stint} — moyenne {format_laptime(s.Mean)}<extra></extra>",
            ))
    # légende des pneus
    for comp in df["Compound"].dropna().unique():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"Pneu {COMPOUND_LABELS.get(comp, comp).lower()}",
                                 marker=dict(color=compound_color(comp), size=9), legendgroup="pneus"))
    lo, hi = df["LapTime"].quantile(0.01), df["LapTime"].quantile(0.99)
    pad = max(0.3, (hi - lo) * 0.08)
    span = (hi + pad) - (lo - pad)
    step = next((s for s in (0.25, 0.5, 1, 2, 5, 10, 20) if span / s <= 10), 30)
    ticks = np.arange(np.floor((lo - pad) / step) * step, hi + pad + step, step)
    fig.update_layout(
        template="telemetrie", height=460, hovermode="closest",
        xaxis=dict(title="Tour", dtick=5 if df["LapNumber"].max() > 25 else 1),
        yaxis=dict(title="Temps au tour", range=[lo - pad, hi + pad], tickvals=ticks,
                   ticktext=[format_laptime(t) for t in ticks]),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
        margin=dict(l=70, r=10, t=40, b=40), uirevision="pace",
    )
    return fig


def box_figure(data, df, drivers) -> go.Figure:
    fig = go.Figure()
    for code in drivers:
        g = df[df["Driver"] == code]
        if g.empty:
            continue
        c = data.driver_color(code)
        fig.add_trace(go.Box(y=g["LapTime"], name=code, marker_color=c, line_color=c, boxmean=True,
                             fillcolor="rgba(0,0,0,0)", hoverinfo="y"))
    fig.update_layout(template="telemetrie", height=320, showlegend=False,
                      yaxis=dict(title="Distribution (s)"), margin=dict(l=60, r=10, t=20, b=30))
    return fig


def summary_table(data, summary) -> dbc.Table:
    header = html.Thead(html.Tr([html.Th(h) for h in
                                 ["Pilote", "Relais", "Pneu", "Tours", "Moyenne", "Médiane", "Meilleur", "Dégr. /tour"]]))
    rows = []
    for s in summary.itertuples(index=False):
        rows.append(html.Tr([
            html.Td([html.Span("", className="swatch", style={"background": data.driver_color(s.Driver)}), s.Driver]),
            html.Td(f"{s.Stint} (T{s.StartLap}–{s.EndLap})"),
            html.Td([html.Span("●", style={"color": compound_color(s.Compound)}),
                     f" {COMPOUND_LABELS.get(s.Compound, s.Compound)}"]),
            html.Td(s.Laps), html.Td(format_laptime(s.Mean), className="mono"),
            html.Td(format_laptime(s.Median), className="mono"), html.Td(format_laptime(s.Best), className="mono"),
            html.Td("—" if not np.isfinite(s.Deg) else f"{s.Deg:+.3f} s", className="mono"),
        ]))
    return dbc.Table([header, html.Tbody(rows)], size="sm", hover=True, responsive=True,
                     className="data-table mb-0", color="dark")


def register(app) -> None:
    @app.callback(Output("pace-hide", "value"), Input("session-key", "data"))
    def default_hidden(key):
        """Hors course (essais, qualifs), les tours de lancement/refroidissement sont aussi masqués."""
        if key and key.get("session") not in ("R", "S"):
            return list(DEFAULT_HIDDEN) + ["slow"]
        return list(DEFAULT_HIDDEN)

    @app.callback(
        Output("pace-graph", "figure"), Output("pace-box", "figure"), Output("pace-table", "children"),
        Output("pace-notice", "children"),
        Input("session-key", "data"), Input("f-drivers", "value"), Input("pace-hide", "value"),
    )
    def update(key, drivers, hide):
        if not key:
            return empty_figure("", 460), empty_figure("", 320), None, None
        data = get_session(key)
        order = driver_order(data)
        selected = [d for d in order if d in (drivers or [])] or order[:5]
        df = pace_laps(data.laps, selected, hide or [])
        if df.empty:
            msg = "Aucun tour représentatif avec ces filtres."
            return empty_figure(msg, 460), empty_figure("", 320), None, notice(msg, "warning")
        summary = stint_summary(df)
        info = None if drivers else notice("Aucun pilote choisi : affichage des 5 premiers du classement.")
        return (pace_figure(data, df, summary, selected), box_figure(data, df, selected),
                summary_table(data, summary), info)
