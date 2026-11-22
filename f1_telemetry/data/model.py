"""Modèle de données normalisé, indépendant de la source (FastF1, démo, direct plus tard).

Toutes les durées sont en secondes (float), les distances en mètres,
les vitesses en km/h. Les vues et les calculs ne connaissent que ce format :
ajouter une source (ex. module direct V3) revient à produire un ``SessionData``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

LAP_COLUMNS = [
    "Driver", "Team", "LapNumber", "LapTime", "Sector1", "Sector2", "Sector3",
    "Compound", "TyreLife", "FreshTyre", "Stint", "PitIn", "PitOut",
    "TrackStatus", "Position", "Deleted", "IsPersonalBest", "LapStart", "LapEnd",
]

TELEMETRY_COLUMNS = [
    "Driver", "LapNumber", "Time", "SessionTime", "Distance",
    "Speed", "RPM", "Gear", "Throttle", "Brake", "DRS", "X", "Y",
]

WEATHER_COLUMNS = ["Time", "AirTemp", "TrackTemp", "Humidity", "Rainfall", "WindSpeed"]

RESULT_COLUMNS = ["Driver", "Position", "GridPosition", "Status", "Points"]

# Codes FastF1 de l'état de piste
TRACK_STATUS_SC = "4"
TRACK_STATUS_RED = "5"
TRACK_STATUS_VSC = ("6", "7")

SESSION_LABELS = {
    "FP1": "Essais libres 1",
    "FP2": "Essais libres 2",
    "FP3": "Essais libres 3",
    "SQ": "Qualifications sprint",
    "SS": "Sprint Shootout",
    "S": "Sprint",
    "Q": "Qualifications",
    "R": "Course",
}


class DataUnavailableError(RuntimeError):
    """Session ou données manquantes — le message est affiché tel quel à l'utilisateur."""


@dataclass(frozen=True)
class SessionKey:
    year: int | str          # int pour les vraies saisons, "demo" pour la démo
    event: str               # nom de l'épreuve (ex. "Monaco Grand Prix")
    session: str             # code de session (FP1, Q, S, R…)

    def slug(self) -> str:
        safe_event = "".join(c if c.isalnum() else "_" for c in self.event).strip("_")
        return f"{self.year}/{safe_event}/{self.session}"

    def to_dict(self) -> dict:
        return {"year": self.year, "event": self.event, "session": self.session}

    @classmethod
    def from_dict(cls, d: dict) -> "SessionKey":
        year = d["year"]
        if isinstance(year, str) and year.isdigit():
            year = int(year)
        return cls(year=year, event=d["event"], session=d["session"])


@dataclass
class SessionData:
    key: SessionKey
    meta: dict
    laps: pd.DataFrame
    telemetry: pd.DataFrame
    weather: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=WEATHER_COLUMNS))
    results: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=RESULT_COLUMNS))

    # ------------------------------------------------------------------ helpers
    @property
    def drivers(self) -> list[dict]:
        return self.meta.get("drivers", [])

    def driver_info(self, code: str) -> dict:
        for d in self.drivers:
            if d["code"] == code:
                return d
        return {"code": code, "name": code, "team": "?", "color": "#888888", "number": ""}

    def driver_color(self, code: str) -> str:
        return self.driver_info(code).get("color", "#888888")

    def teams(self) -> list[str]:
        seen: list[str] = []
        for d in self.drivers:
            if d["team"] not in seen:
                seen.append(d["team"])
        return seen

    def drivers_of_team(self, team: str) -> list[str]:
        return [d["code"] for d in self.drivers if d["team"] == team]

    def lap_telemetry(self, driver: str, lap: int) -> pd.DataFrame:
        tel = self.telemetry
        out = tel[(tel["Driver"] == driver) & (tel["LapNumber"] == lap)]
        return out.sort_values("Distance").reset_index(drop=True)

    def has_telemetry(self, driver: str) -> bool:
        return bool((self.telemetry["Driver"] == driver).any())

    @property
    def is_race_like(self) -> bool:
        return self.key.session in ("R", "S")
