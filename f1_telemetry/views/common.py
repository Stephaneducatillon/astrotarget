"""Fonctions partagées par les vues."""
from __future__ import annotations

import dash_bootstrap_components as dbc

from data.model import SessionData, SessionKey
from data.repository import get_repository


def get_session(key: dict) -> SessionData:
    return get_repository().get(SessionKey.from_dict(key))


def notice(message: str, color: str = "secondary"):
    return dbc.Alert(message, color=color, className="py-2 small mb-2")
