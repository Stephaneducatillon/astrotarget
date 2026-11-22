"""Chargement et nettoyage d'une session réelle via FastF1.

Le résultat est un ``SessionData`` normalisé (secondes, mètres, km/h), avec
la télémétrie de chaque tour découpée aux bornes exactes du tour : la
distance repart de 0 à chaque tour, ce qui permet de comparer les pilotes à
distance parcourue égale.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .model import (
    LAP_COLUMNS, RESULT_COLUMNS, TELEMETRY_COLUMNS, WEATHER_COLUMNS,
    DataUnavailableError, SessionData, SessionKey,
)

log = logging.getLogger(__name__)

_NUMERIC_CHANNELS = ["Speed", "RPM", "Throttle", "X", "Y"]
_STEP_CHANNELS = ["Gear", "Brake", "DRS"]


def _fastf1():
    import fastf1  # import paresseux : la démo et les tests n'en ont pas besoin
    return fastf1


def enable_cache(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    _fastf1().Cache.enable_cache(str(cache_dir))


# ----------------------------------------------------------------------------- calendrier
def event_names(year: int) -> list[str]:
    """Grands Prix déjà disputés (les données n'existent qu'après la session)."""
    schedule = _fastf1().get_event_schedule(year, include_testing=False)
    dates = pd.to_datetime(schedule["EventDate"], errors="coerce")
    past = schedule[dates.isna() | (dates <= pd.Timestamp.now())]
    return [str(n) for n in past["EventName"].tolist()]


def session_codes(year: int, event: str) -> list[str]:
    ev = _fastf1().get_event(year, event)
    codes = []
    for i in range(1, 6):
        name = ev.get(f"Session{i}")
        if not isinstance(name, str) or not name:
            continue
        codes.append(_session_code(name))
    return [c for c in codes if c]


def _session_code(name: str) -> str | None:
    mapping = {
        "Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3",
        "Qualifying": "Q", "Sprint Qualifying": "SQ", "Sprint Shootout": "SS",
        "Sprint": "S", "Race": "R",
    }
    return mapping.get(name)


# ----------------------------------------------------------------------------- utilitaires
def _seconds(series: pd.Series) -> pd.Series:
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds()
    return pd.to_numeric(series, errors="coerce")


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


# ----------------------------------------------------------------------------- chargement
def load_session(key: SessionKey, progress=None) -> SessionData:
    def step(msg: str) -> None:
        log.info("%s — %s", key.slug(), msg)
        if progress:
            progress(msg)

    ff1 = _fastf1()
    try:
        session = ff1.get_session(int(key.year), key.event, key.session)
    except Exception as exc:  # noqa: BLE001 — message utilisateur
        raise DataUnavailableError(f"Session introuvable : {key.year} {key.event} {key.session} ({exc})")

    step("Téléchargement depuis les serveurs F1…")
    try:
        session.load(laps=True, telemetry=True, weather=True, messages=True)
    except Exception as exc:  # noqa: BLE001
        raise DataUnavailableError(f"Impossible de charger la session ({exc}).")

    try:
        raw_laps = session.laps
    except Exception:  # noqa: BLE001
        raise DataUnavailableError("Aucun tour disponible pour cette session.")
    if raw_laps is None or raw_laps.empty:
        raise DataUnavailableError("Aucun tour disponible pour cette session.")

    step("Nettoyage des tours…")
    results = session.results
    drivers = []
    teammate_count: dict[str, int] = {}
    for _, r in results.iterrows():
        code = str(r.get("Abbreviation") or "")
        if not code:
            continue
        team = str(r.get("TeamName") or "?")
        idx = teammate_count.get(team, 0)
        teammate_count[team] = idx + 1
        drivers.append({
            "code": code, "name": str(r.get("FullName") or code), "team": team,
            "number": str(r.get("DriverNumber") or ""), "team_color": _hex(r.get("TeamColor")),
            "teammate_index": idx,
        })

    laps = pd.DataFrame({
        "Driver": raw_laps["Driver"].astype(str),
        "Team": raw_laps["Team"].astype(str),
        "LapNumber": pd.to_numeric(raw_laps["LapNumber"], errors="coerce"),
        "LapTime": _seconds(raw_laps["LapTime"]),
        "Sector1": _seconds(raw_laps["Sector1Time"]),
        "Sector2": _seconds(raw_laps["Sector2Time"]),
        "Sector3": _seconds(raw_laps["Sector3Time"]),
        "Compound": raw_laps["Compound"].fillna("UNKNOWN").astype(str).str.upper(),
        "TyreLife": pd.to_numeric(raw_laps["TyreLife"], errors="coerce"),
        "FreshTyre": raw_laps["FreshTyre"].fillna(False).astype(bool),
        "Stint": pd.to_numeric(raw_laps["Stint"], errors="coerce"),
        "PitIn": raw_laps["PitInTime"].notna(),
        "PitOut": raw_laps["PitOutTime"].notna(),
        "TrackStatus": raw_laps["TrackStatus"].fillna("").astype(str),
        "Position": pd.to_numeric(raw_laps["Position"], errors="coerce"),
        "Deleted": raw_laps["Deleted"].fillna(False).astype(bool) if "Deleted" in raw_laps else False,
        "IsPersonalBest": raw_laps["IsPersonalBest"].fillna(False).astype(bool),
        "LapStart": _seconds(raw_laps["LapStartTime"]),
        "LapEnd": _seconds(raw_laps["Time"]),
    })
    laps = laps.dropna(subset=["LapNumber"])
    laps["LapNumber"] = laps["LapNumber"].astype(int)
    # Le premier tour de course démarre avant le départ : sa borne de début peut manquer
    missing_start = laps["LapStart"].isna() & laps["LapEnd"].notna() & laps["LapTime"].notna()
    laps.loc[missing_start, "LapStart"] = laps.loc[missing_start, "LapEnd"] - laps.loc[missing_start, "LapTime"]
    laps = laps[LAP_COLUMNS].reset_index(drop=True)

    step("Découpage de la télémétrie par tour…")
    tel_frames = []
    number_of = {d["code"]: d["number"] for d in drivers}
    for code in laps["Driver"].unique():
        num = number_of.get(code)
        try:
            car = session.car_data[num]
            pos = session.pos_data[num]
            merged = car.merge_channels(pos)
        except Exception as exc:  # noqa: BLE001 — télémétrie absente pour ce pilote
            log.warning("Télémétrie absente pour %s : %s", code, exc)
            continue
        merged = pd.DataFrame(merged)
        tel = pd.DataFrame({
            "SessionTime": _seconds(merged["SessionTime"]),
            "Speed": pd.to_numeric(merged.get("Speed"), errors="coerce"),
            "RPM": pd.to_numeric(merged.get("RPM"), errors="coerce"),
            "Gear": pd.to_numeric(merged.get("nGear"), errors="coerce"),
            "Throttle": pd.to_numeric(merged.get("Throttle"), errors="coerce").clip(0, 100),
            "Brake": (pd.to_numeric(merged["Brake"].astype(object).map(lambda v: 1.0 if v is True or v == 1 else 0.0))
                      if "Brake" in merged else 0.0),
            "DRS": _normalize_drs(merged.get("DRS", pd.Series(0, index=merged.index))),
            "X": pd.to_numeric(merged.get("X"), errors="coerce") / 10.0,  # 1/10 m → m
            "Y": pd.to_numeric(merged.get("Y"), errors="coerce") / 10.0,
        }).interpolate(limit_direction="both")
        tel_frames.append(split_laps(tel, laps[laps["Driver"] == code], code))
    telemetry = (pd.concat(tel_frames, ignore_index=True) if tel_frames
                 else pd.DataFrame(columns=TELEMETRY_COLUMNS))

    step("Météo, résultats et circuit…")
    weather = pd.DataFrame(columns=WEATHER_COLUMNS)
    try:
        w = session.weather_data
        weather = pd.DataFrame({
            "Time": _seconds(w["Time"]), "AirTemp": w["AirTemp"], "TrackTemp": w["TrackTemp"],
            "Humidity": w["Humidity"], "Rainfall": w["Rainfall"].astype(bool),
            "WindSpeed": w["WindSpeed"],
        })[WEATHER_COLUMNS]
    except Exception as exc:  # noqa: BLE001
        log.warning("Météo indisponible : %s", exc)

    res = pd.DataFrame({
        "Driver": results["Abbreviation"].astype(str),
        "Position": pd.to_numeric(results["Position"], errors="coerce"),
        "GridPosition": pd.to_numeric(results.get("GridPosition"), errors="coerce"),
        "Status": results.get("Status", pd.Series("", index=results.index)).astype(str),
        "Points": pd.to_numeric(results.get("Points"), errors="coerce"),
    })[RESULT_COLUMNS]

    rotation, corners = 0.0, []
    try:
        info = session.get_circuit_info()
        rotation = float(info.rotation)
        for c in info.corners.itertuples(index=False):
            corners.append({"number": int(c.Number), "letter": str(c.Letter or ""),
                            "x": float(c.X) / 10.0, "y": float(c.Y) / 10.0,
                            "distance": float(c.Distance)})
    except Exception as exc:  # noqa: BLE001
        log.warning("Infos circuit indisponibles : %s", exc)

    track_status = []
    try:
        ts = session.track_status
        track_status = [{"time": float(t.total_seconds()), "status": str(s), "message": str(m)}
                        for t, s, m in zip(ts["Time"], ts["Status"], ts["Message"])]
    except Exception:  # noqa: BLE001
        pass

    ev = session.event
    meta = {
        "year": int(key.year), "event": key.event, "session_name": str(session.name),
        "circuit": str(ev.get("Location", "")), "country": str(ev.get("Country", "")),
        "date": str(getattr(session, "date", "") or ""), "drivers": drivers,
        "rotation": rotation, "corners": corners, "track_status": track_status,
        "source": "fastf1",
    }
    if not telemetry.empty:
        lengths = telemetry.groupby(["Driver", "LapNumber"])["Distance"].max()
        meta["track_length"] = float(lengths.median())

    return SessionData(key=key, meta=meta, laps=laps, telemetry=telemetry,
                       weather=weather, results=res)
