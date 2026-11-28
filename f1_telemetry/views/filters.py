"""En-tête de filtres commun à toutes les vues (F1) et chargement de session."""
from __future__ import annotations

import numpy as np
import dash_bootstrap_components as dbc
from dash import Input, Output, State, ctx, dcc, html, no_update

import config
from data import demo_source
from data.model import DataUnavailableError, SessionKey
from data.repository import get_repository, session_label

from .common import get_session


def _year_label(y) -> str:
    return "Démo" if y == demo_source.DEMO_YEAR else str(y)


def layout() -> html.Div:
    repo = get_repository()
    years = [{"label": _year_label(y), "value": str(y)} for y in repo.years()]
    default_year = config.DEFAULT_YEAR or str(repo.years()[0])

    def field(label, component, md=2, lg=None):
        return dbc.Col([dbc.Label(label, className="filter-label"), component],
                       xs=12, sm=6, md=md, lg=lg or md, className="mb-2")

    filters = dbc.Row([
        field("Année", dcc.Dropdown(id="f-year", options=years, value=default_year,
                                    clearable=False, searchable=False), md=2, lg=1),
        field("Grand Prix", dcc.Dropdown(id="f-event", clearable=False, placeholder="Grand Prix…"), md=4, lg=3),
        field("Session", dcc.Dropdown(id="f-session", clearable=False, searchable=False,
                                      placeholder="Session…"), md=3, lg=2),
        field("Écuries", dcc.Dropdown(id="f-teams", multi=True, placeholder="Toutes"), md=3, lg=2),
        field("Pilotes", dcc.Dropdown(id="f-drivers", multi=True, placeholder="Choisir…"), md=12, lg=4),
    ], className="g-2")

    return html.Div([
        dbc.Navbar(dbc.Container([
            html.Span([html.Span("●", className="brand-dot"), " Télémétrie F1"], className="navbar-brand"),
            html.Div(id="session-title", className="session-title d-none d-md-block"),
            dbc.Button("Filtres", id="filters-toggle", size="sm", color="secondary",
                       outline=True, className="d-md-none filters-toggle", n_clicks=0),
        ], fluid=True), color="dark", dark=True, className="topbar"),
        dbc.Collapse(dbc.Container(filters, fluid=True, className="pt-2"),
                     id="filters-collapse", is_open=False, className="filters-collapse"),
        dbc.Container([
            html.Div(id="session-title-mobile", className="session-title d-md-none"),
            dcc.Loading(html.Div(id="session-status"), type="default",
                        overlay_style={"visibility": "visible", "opacity": 0.6},
                        custom_spinner=html.Div([dbc.Spinner(size="sm", color="info"),
                                                 html.Span(" Chargement de la session… Au premier accès, "
                                                           "le téléchargement depuis les serveurs F1 peut "
                                                           "prendre 1 à 2 minutes.", className="ms-2")],
                                                className="loading-msg")),
        ], fluid=True),
        dcc.Store(id="session-key"),
    ])


def register(app) -> None:
    repo = get_repository()

    @app.callback(Output("filters-collapse", "is_open"), Input("filters-toggle", "n_clicks"),
                  State("filters-collapse", "is_open"), prevent_initial_call=True)
    def toggle(n, is_open):
        return not is_open

    @app.callback(Output("f-event", "options"), Output("f-event", "value"), Input("f-year", "value"))
    def events(year):
        if not year:
            return [], None
        y = int(year) if year.isdigit() else year
        names = repo.events(y)
        opts = [{"label": n, "value": n} for n in names]
        return opts, (names[-1] if names else None)  # dernier Grand Prix disputé par défaut

    @app.callback(Output("f-session", "options"), Output("f-session", "value"),
                  Input("f-event", "value"), State("f-year", "value"), State("f-session", "value"))
    def sessions(event, year, current):
        if not event or not year:
            return [], None
        y = int(year) if year.isdigit() else year
        codes = repo.sessions(y, event)
        opts = [{"label": session_label(c), "value": c} for c in codes]
        value = current if current in codes else ("Q" if "Q" in codes else (codes[-1] if codes else None))
        return opts, value

    @app.callback(
        Output("session-key", "data"),
        Output("session-status", "children"),
        Output("session-title", "children"),
        Output("session-title-mobile", "children"),
        Output("f-teams", "options"), Output("f-teams", "value"),
        Output("f-drivers", "options"), Output("f-drivers", "value"),
        Input("f-session", "value"),
        State("f-event", "value"), State("f-year", "value"),
    )
    def load(session, event, year):
        if not (session and event and year):
            return (None, dbc.Alert("Choisissez une année, un Grand Prix et une session.", color="secondary",
                                    className="mt-2 mb-0 py-2"), "", "", [], [], [], [])
        key = SessionKey.from_dict({"year": year, "event": event, "session": session})
        try:
            data = get_session(key.to_dict())
        except DataUnavailableError as exc:
            return (None, dbc.Alert(str(exc), color="warning", className="mt-2 mb-0 py-2"),
                    "", "", [], [], [], [])
        except Exception as exc:  # noqa: BLE001 — réseau, serveurs F1…
            return (None, dbc.Alert(f"Chargement impossible : {exc}", color="danger", className="mt-2 mb-0 py-2"),
                    "", "", [], [], [], [])

        from analysis.strategy import driver_order
        order = driver_order(data)
        team_opts = [{"label": t, "value": t} for t in data.teams()]
        driver_opts = []
        for code in order:
            info = data.driver_info(code)
            driver_opts.append({
                "label": html.Span([html.Span("■ ", style={"color": info["color"]}),
                                    f"{code} — {info['name']}"]),
                "value": code, "search": f"{code} {info['name']} {info['team']}",
            })
        default_drivers = order[:2]
        title = _title(data)
        status = _weather_badges(data)
        return key.to_dict(), status, title, title, team_opts, [], driver_opts, default_drivers

    @app.callback(Output("f-drivers", "value", allow_duplicate=True),
                  Input("f-teams", "value"), State("f-drivers", "value"), State("session-key", "data"),
                  prevent_initial_call=True)
    def team_preselect(teams, drivers, key):
        """Choisir une écurie présélectionne ses deux pilotes."""
        if not key or ctx.triggered_id != "f-teams":
            return no_update
        data = get_session(key)
        teams = teams or []
        drivers = list(drivers or [])
        team_of = {d["code"]: d["team"] for d in data.drivers}
        # retire les pilotes des écuries désélectionnées, ajoute ceux des écuries choisies
        kept = [d for d in drivers if not teams or team_of.get(d) in teams]
        for t in teams:
            for code in data.drivers_of_team(t):
                if code not in kept:
                    kept.append(code)
        return kept


def _title(data) -> html.Span:
    m = data.meta
    year = "" if m.get("year") == demo_source.DEMO_YEAR else f" {m.get('year')}"
    return html.Span([html.B(f"{m.get('event')}{year}"), f" · {m.get('session_name')}",
                      html.Span(f" · {m.get('circuit')}", className="text-muted")])


def _weather_badges(data):
    w = data.weather
    badges = []
    if w is not None and not w.empty:
        rain = bool(w["Rainfall"].astype(bool).any())
        badges += [
            dbc.Badge(f"Air {np.nanmean(w['AirTemp']):.1f} °C", color="dark", className="me-1 wx"),
            dbc.Badge(f"Piste {np.nanmin(w['TrackTemp']):.0f}–{np.nanmax(w['TrackTemp']):.0f} °C",
                      color="dark", className="me-1 wx"),
            dbc.Badge("Pluie" if rain else "Sec", color="primary" if rain else "dark", className="me-1 wx"),
        ]
    n = data.laps["Driver"].nunique()
    # pilotes ayant bouclé au moins un tour chronométré mais sans télémétrie (pas les abandons au 1er tour)
    timed = data.laps.dropna(subset=["LapTime"])["Driver"].unique()
    missing = [d for d in timed if not data.has_telemetry(d)]
    badges.append(dbc.Badge(f"{n} pilotes · {int(data.laps['LapNumber'].max())} tours",
                            color="dark", className="me-1 wx"))
    out = [html.Div(badges, className="mt-2")]
    if missing:
        out.append(dbc.Alert(f"Télémétrie absente pour : {', '.join(missing)}.", color="warning",
                             className="mt-2 mb-0 py-1 small"))
    return out
