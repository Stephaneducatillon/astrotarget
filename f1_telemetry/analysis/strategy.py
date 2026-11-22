"""Stratégie (F5) : relais de pneus, arrêts et positions tour par tour."""
from __future__ import annotations

import pandas as pd

from data.model import SessionData


def stints(laps: pd.DataFrame) -> pd.DataFrame:
    cols = ["Driver", "Stint", "Compound", "StartLap", "EndLap", "Laps", "TyreLifeStart", "Fresh"]
    df = laps.dropna(subset=["Stint"])
    rows = []
    for (driver, stint), g in df.groupby(["Driver", "Stint"], sort=False):
        g = g.sort_values("LapNumber")
        compound = g["Compound"].mode()
        rows.append({
            "Driver": driver, "Stint": int(stint),
            "Compound": compound.iloc[0] if not compound.empty else "UNKNOWN",
            "StartLap": int(g["LapNumber"].min()), "EndLap": int(g["LapNumber"].max()),
            "Laps": int(len(g)),
            "TyreLifeStart": float(g["TyreLife"].iloc[0]) if pd.notna(g["TyreLife"].iloc[0]) else None,
            "Fresh": bool(g["FreshTyre"].iloc[0]),
        })
    return pd.DataFrame(rows, columns=cols)


def pit_stops(laps: pd.DataFrame) -> pd.DataFrame:
    """Un arrêt = un tour d'entrée aux stands suivi d'un changement de relais."""
    df = laps.sort_values(["Driver", "LapNumber"])
    rows = []
    for driver, g in df.groupby("Driver", sort=False):
        g = g.reset_index(drop=True)
        for i, r in g.iterrows():
            if not r["PitIn"] or i + 1 >= len(g):
                continue
            nxt = g.iloc[i + 1]
            rows.append({"Driver": driver, "Lap": int(r["LapNumber"]),
                         "From": r["Compound"], "To": nxt["Compound"]})
    return pd.DataFrame(rows, columns=["Driver", "Lap", "From", "To"])


def positions(laps: pd.DataFrame) -> pd.DataFrame:
    df = laps.dropna(subset=["Position"])
    if df.empty:
        return pd.DataFrame()
    return df.pivot_table(index="LapNumber", columns="Driver", values="Position", aggfunc="first")


def driver_order(data: SessionData) -> list[str]:
    """Ordre d'affichage : classement final, sinon dernier classement connu."""
    res = data.results.dropna(subset=["Position"]) if not data.results.empty else data.results
    order = res.sort_values("Position")["Driver"].tolist() if not res.empty else []
    known = set(order)
    rest = data.laps.sort_values("LapNumber").groupby("Driver")["Position"].last().sort_values()
    order += [d for d in rest.index if d not in known]
    order += [d["code"] for d in data.drivers if d["code"] not in order and d["code"] in set(data.laps["Driver"])]
    return order
