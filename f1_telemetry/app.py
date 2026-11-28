"""Dashboard télémétrie F1 — point d'entrée de l'application Dash.

Lancement local :   ALLOW_NO_AUTH=1 python app.py
Production :        APP_PASSWORD=... gunicorn app:server -b 0.0.0.0:7860
"""
from __future__ import annotations

import logging
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dash  # noqa: E402
import dash_bootstrap_components as dbc  # noqa: E402
from dash import html  # noqa: E402

import config  # noqa: E402
from views import comparison, filters, pace, replay, strategy  # noqa: E402
from views import theme  # noqa: E402,F401 — enregistre le thème Plotly

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("f1dash")


def build_layout() -> html.Div:
    tabs = dbc.Tabs([
        dbc.Tab(comparison.layout(), label="Comparaison", tab_id="tab-cmp"),
        dbc.Tab(pace.layout(), label="Rythme", tab_id="tab-pace"),
        dbc.Tab(strategy.layout(), label="Stratégie", tab_id="tab-strat"),
        dbc.Tab(replay.layout(), label="Replay", tab_id="tab-replay"),
    ], id="main-tabs", active_tab="tab-cmp", className="main-tabs")
    return html.Div([
        filters.layout(),
        dbc.Container(tabs, fluid=True, className="pb-4"),
        html.Footer("Usage personnel, non commercial. Données : "
                    f"{'FastF1' if config.DATA_SOURCE == 'fastf1' else 'OpenF1'}. Sans lien avec la Formule 1.",
                    className="footer"),
    ])


def create_app() -> dash.Dash:
    app = dash.Dash(
        __name__,
        title="Télémétrie F1",
        update_title=None,
        suppress_callback_exceptions=True,
        meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"},
                   {"name": "theme-color", "content": theme.BG}],
    )
    _protect(app)
    app.layout = build_layout
    filters.register(app)
    comparison.register(app)
    pace.register(app)
    strategy.register(app)
    replay.register(app)
    return app


def _protect(app: dash.Dash) -> None:
    """F6 — mot de passe obligatoire (HTTP Basic, à servir derrière le HTTPS de l'hébergeur)."""
    if config.APP_PASSWORD:
        import dash_auth
        dash_auth.BasicAuth(app, {config.APP_USERNAME: config.APP_PASSWORD},
                            secret_key=config.SECRET_KEY or secrets.token_hex(32))
        log.info("Accès protégé par mot de passe (utilisateur « %s »).", config.APP_USERNAME)
    elif config.ALLOW_NO_AUTH:
        log.warning("ALLOW_NO_AUTH=1 : application SANS mot de passe (développement uniquement).")
    else:
        raise SystemExit(
            "APP_PASSWORD n'est pas défini. Définissez-le (secret de l'hébergeur) "
            "ou ALLOW_NO_AUTH=1 pour un usage local."
        )


app = create_app()
server = app.server

if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
