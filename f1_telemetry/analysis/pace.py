"""Rythme de course (F4) : tours représentatifs et moyennes par relais."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.model import TRACK_STATUS_RED, TRACK_STATUS_SC, TRACK_STATUS_VSC

DEFAULT_HIDDEN = ("sc", "pit", "first")

HIDE_OPTIONS = {
    "sc": "Safety car / VSC / drapeau rouge",
    "pit": "Tours d'entrée et de sortie des stands",
    "first": "Premier tour",
    "slow": "Tours anormalement lents (> 107 % de la médiane)",
}


def classify_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des indicateurs booléens expliquant pourquoi un tour est faussé."""
    out = laps.copy()
    status = out["TrackStatus"].fillna("").astype(str)
    out["is_sc"] = (status.str.contains(TRACK_STATUS_SC, regex=False)
                    | status.str.contains(TRACK_STATUS_RED, regex=False)
                    | status.apply(lambda s: any(c in s for c in TRACK_STATUS_VSC)))
    out["is_pit"] = out["PitIn"].astype(bool) | out["PitOut"].astype(bool)
    out["is_first"] = out["LapNumber"] == 1
    med = out.loc[~out["is_sc"] & ~out["is_pit"] & ~out["is_first"], "LapTime"].median()
    out["is_slow"] = out["LapTime"] > (med * 1.07 if np.isfinite(med) else np.inf)
    return out


def pace_laps(laps: pd.DataFrame, drivers: list[str] | None = None,
              hide: tuple[str, ...] | list[str] = DEFAULT_HIDDEN) -> pd.DataFrame:
    df = classify_laps(laps)
    df = df[df["LapTime"].notna()]
    if drivers:
        df = df[df["Driver"].isin(drivers)]
    mask = pd.Series(False, index=df.index)
    for key in hide:
        col = f"is_{key}"
        if col in df:
            mask |= df[col]
    return df[~mask]


def stint_summary(pace: pd.DataFrame) -> pd.DataFrame:
    """Moyenne, médiane, meilleur tour et dégradation (s/tour) par relais."""
    rows = []
    for (driver, stint), g in pace.groupby(["Driver", "Stint"], sort=False):
        g = g.sort_values("LapNumber")
        slope = np.nan
        if len(g) >= 3:
            slope = float(np.polyfit(g["LapNumber"].to_numpy(float), g["LapTime"].to_numpy(float), 1)[0])
        rows.append({
            "Driver": driver, "Stint": int(stint) if pd.notna(stint) else 0,
            "Compound": g["Compound"].mode().iloc[0] if not g["Compound"].mode().empty else "UNKNOWN",
            "StartLap": int(g["LapNumber"].min()), "EndLap": int(g["LapNumber"].max()),
            "Laps": int(len(g)), "Mean": float(g["LapTime"].mean()),
            "Median": float(g["LapTime"].median()), "Best": float(g["LapTime"].min()),
            "Deg": slope,
        })
    cols = ["Driver", "Stint", "Compound", "StartLap", "EndLap", "Laps", "Mean", "Median", "Best", "Deg"]
    return pd.DataFrame(rows, columns=cols)
