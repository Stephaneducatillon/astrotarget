"""Comparaison de tours à distance parcourue égale (F2, F3).

Règle : les pilotes sont comparés au même point du tour, pas au même instant.
Chaque tour est ramené à une longueur commune (moyenne des tours comparés) pour
absorber les petites différences de trajectoire, puis rééchantillonné sur une
grille de distance commune. L'écart cumulé au point d est
``temps_pilote(d) - temps_référence(d)`` ; en fin de tour il vaut exactement la
différence des temps au tour.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.model import DataUnavailableError, SessionData

CONTINUOUS = ("Speed", "Throttle", "RPM", "X", "Y")
STEPPED = ("Gear", "Brake", "DRS")


@dataclass
class LapTrace:
    driver: str
    lap: int
    lap_time: float
    channels: dict[str, np.ndarray]   # sur la grille de distance commune
    time: np.ndarray                  # temps écoulé depuis le début du tour


def best_lap(data: SessionData, driver: str) -> int:
    """Meilleur tour valide disposant de télémétrie."""
    laps = data.laps[(data.laps["Driver"] == driver) & data.laps["LapTime"].notna()]
    if laps.empty:
        raise DataUnavailableError(f"Aucun tour chronométré pour {driver}.")
    with_tel = set(data.telemetry.loc[data.telemetry["Driver"] == driver, "LapNumber"].unique())
    if not with_tel:
        raise DataUnavailableError(f"Télémétrie absente pour {driver} dans cette session.")
    laps = laps[laps["LapNumber"].isin(with_tel)]
    clean = laps[~laps["Deleted"].astype(bool) & ~laps["PitIn"].astype(bool) & ~laps["PitOut"].astype(bool)]
    pb = clean[clean["IsPersonalBest"].astype(bool)]
    pool = pb if not pb.empty else (clean if not clean.empty else laps)
    if pool.empty:
        raise DataUnavailableError(f"Aucun tour avec télémétrie pour {driver}.")
    return int(pool.loc[pool["LapTime"].idxmin(), "LapNumber"])


def lap_options(data: SessionData, driver: str) -> list[dict]:
    laps = data.laps[(data.laps["Driver"] == driver) & data.laps["LapTime"].notna()]
    with_tel = set(data.telemetry.loc[data.telemetry["Driver"] == driver, "LapNumber"].unique())
    opts = []
    for row in laps.sort_values("LapNumber").itertuples(index=False):
        if row.LapNumber not in with_tel:
            continue
        flags = []
        if row.PitOut:
            flags.append("sortie stands")
        if row.PitIn:
            flags.append("entrée stands")
        if row.Deleted:
            flags.append("supprimé")
        label = f"Tour {row.LapNumber} — {format_laptime(row.LapTime)}"
        if flags:
            label += f" ({', '.join(flags)})"
        opts.append({"label": label, "value": int(row.LapNumber)})
    return opts


def format_laptime(seconds: float | None) -> str:
    if seconds is None or not np.isfinite(seconds):
        return "—"
    minutes, sec = divmod(float(seconds), 60)
    return f"{int(minutes)}:{sec:06.3f}" if minutes else f"{sec:.3f}"


def _trace(tel: pd.DataFrame, grid: np.ndarray, length: float) -> tuple[dict, np.ndarray]:
    tel = tel.sort_values("Distance").drop_duplicates("Distance")
    dist = tel["Distance"].to_numpy(float)
    if len(dist) < 5 or dist[-1] <= 0:
        raise DataUnavailableError("Télémétrie insuffisante pour ce tour.")
    d_norm = dist * (length / dist[-1])
    channels = {}
    for c in CONTINUOUS:
        channels[c] = np.interp(grid, d_norm, tel[c].to_numpy(float))
    idx = np.clip(np.searchsorted(d_norm, grid, side="right") - 1, 0, len(d_norm) - 1)
    for c in STEPPED:
        channels[c] = tel[c].to_numpy(float)[idx]
    time = np.interp(grid, d_norm, tel["Time"].to_numpy(float))
    return channels, time


def compare_laps(data: SessionData, selections: list[tuple[str, int | None]], points: int = 1200) -> dict:
    """Construit la comparaison de 1 à N tours. Le premier pilote est la référence."""
    if not selections:
        raise DataUnavailableError("Choisissez au moins un pilote.")
    resolved = []
    errors = []
    for driver, lap in selections:
        try:
            lap = lap if lap is not None else best_lap(data, driver)
            tel = data.lap_telemetry(driver, lap)
            if tel.empty:
                raise DataUnavailableError(f"Télémétrie absente pour {driver}, tour {lap}.")
            resolved.append((driver, int(lap), tel))
        except DataUnavailableError as exc:
            errors.append(str(exc))
    if not resolved:
        raise DataUnavailableError(" ".join(errors) or "Aucune télémétrie disponible.")

    length = float(np.mean([t["Distance"].max() for _, _, t in resolved]))
    grid = np.linspace(0.0, length, points)
    traces: list[LapTrace] = []
    for driver, lap, tel in resolved:
        channels, time = _trace(tel, grid, length)
        row = data.laps[(data.laps["Driver"] == driver) & (data.laps["LapNumber"] == lap)]
        lap_time = float(row["LapTime"].iloc[0]) if not row.empty else float(time[-1])
        traces.append(LapTrace(driver, lap, lap_time, channels, time))

    ref = traces[0]
    deltas = [t.time - ref.time for t in traces]
    mini = minisectors(grid, [t.time for t in traces], n=_n_minisectors())
    return {
        "distance": grid,
        "length": length,
        "traces": traces,
        "deltas": deltas,
        "minisectors": mini,
        "warnings": errors,
    }


def _n_minisectors() -> int:
    import config
    return config.MINISECTORS


def minisectors(grid: np.ndarray, times: list[np.ndarray], n: int = 25) -> dict:
    """Pilote le plus rapide par mini-secteur (segments de longueur égale)."""
    edges = np.linspace(grid[0], grid[-1], n + 1)
    seg_times = np.array([np.diff(np.interp(edges, grid, t)) for t in times])  # (pilotes, n)
    fastest = np.argmin(seg_times, axis=0)
    seg_index = np.clip(np.searchsorted(edges, grid, side="right") - 1, 0, n - 1)
    return {"edges": edges, "fastest": fastest, "segment_of_point": seg_index, "segment_times": seg_times}


def delta_at(comparison: dict, distance: float) -> list[float]:
    grid = comparison["distance"]
    return [float(np.interp(distance, grid, d)) for d in comparison["deltas"]]


def rotate(x: np.ndarray, y: np.ndarray, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.deg2rad(degrees)
    return x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
