"""Traitements communs aux sources : découpage de la télémétrie par tour, couleurs, DRS."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import TELEMETRY_COLUMNS

_NUMERIC_CHANNELS = ["Speed", "RPM", "Throttle", "X", "Y"]
_STEP_CHANNELS = ["Gear", "Brake", "DRS"]


def _hex(color) -> str:
    if not isinstance(color, str) or not color or color.lower() == "nan":
        return "#888888"
    return color if color.startswith("#") else f"#{color}"


def split_laps(tel: pd.DataFrame, laps: pd.DataFrame, driver: str) -> pd.DataFrame:
    """Découpe la télémétrie continue d'un pilote en tours.

    ``tel`` : colonnes SessionTime (s) + canaux. ``laps`` : LapNumber, LapStart, LapEnd (s).
    Des points interpolés sont ajoutés exactement aux bornes de chaque tour, puis
    la distance est intégrée depuis la vitesse et repart de 0 à chaque tour.
    """
    tel = tel.dropna(subset=["SessionTime"]).sort_values("SessionTime")
    tel = tel.drop_duplicates("SessionTime")
    if len(tel) < 2:
        return pd.DataFrame(columns=TELEMETRY_COLUMNS)
    t = tel["SessionTime"].to_numpy(float)
    chans = {c: tel[c].to_numpy(float) for c in _NUMERIC_CHANNELS + _STEP_CHANNELS if c in tel}
    out = []
    for lap in laps.itertuples(index=False):
        start, end = lap.LapStart, lap.LapEnd
        if not (np.isfinite(start) and np.isfinite(end)) or end <= start:
            continue
        if end < t[0] or start > t[-1]:
            continue
        i0, i1 = np.searchsorted(t, start, side="right"), np.searchsorted(t, end, side="left")
        times = np.concatenate([[start], t[i0:i1], [end]])
        row = {"SessionTime": times, "Time": times - start}
        for c, values in chans.items():
            if c in _STEP_CHANNELS:
                idx = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 1)
                row[c] = values[idx]
            else:
                row[c] = np.interp(times, t, values)
        df = pd.DataFrame(row)
        speed_ms = df["Speed"].to_numpy() / 3.6
        dt = np.diff(times)
        df["Distance"] = np.concatenate([[0.0], np.cumsum((speed_ms[1:] + speed_ms[:-1]) / 2 * dt)])
        df["Driver"] = driver
        df["LapNumber"] = int(lap.LapNumber)
        out.append(df)
    if not out:
        return pd.DataFrame(columns=TELEMETRY_COLUMNS)
    res = pd.concat(out, ignore_index=True)
    for c in TELEMETRY_COLUMNS:
        if c not in res:
            res[c] = np.nan
    return res[TELEMETRY_COLUMNS]


def _normalize_drs(values: pd.Series) -> pd.Series:
    # FastF1 : 0/1 fermé, 8 = éligible, 10/12/14 = ouvert
    v = pd.to_numeric(values, errors="coerce").fillna(0)
    return (v >= 10).astype(float)
