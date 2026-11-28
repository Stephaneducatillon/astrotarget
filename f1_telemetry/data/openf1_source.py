"""Chargement et nettoyage d'une session via l'API OpenF1 (gratuite pour l'historique, depuis 2023).

Produit le même ``SessionData`` normalisé que la source FastF1 : les vues et les
calculs n'ont rien à changer. Les temps sont exprimés en secondes depuis le
début officiel de la session.
"""
from __future__ import annotations

import io
import logging
import re
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import requests

from .model import (
    LAP_COLUMNS, RESULT_COLUMNS, TELEMETRY_COLUMNS, WEATHER_COLUMNS,
    DataUnavailableError, SessionData, SessionKey,
)
from .processing import _hex, _normalize_drs, split_laps

log = logging.getLogger(__name__)

BASE_URL = "https://api.openf1.org/v1"
FIRST_YEAR = 2023
_MIN_INTERVAL = 0.4  # s entre deux requêtes (limite de débit de l'offre gratuite)
_last_request = 0.0
_http = requests.Session()
_http.headers["User-Agent"] = "f1-telemetry-dashboard"

SESSION_CODES = {
    "Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3",
    "Qualifying": "Q", "Sprint Qualifying": "SQ", "Sprint Shootout": "SS",
    "Sprint": "S", "Race": "R",
}


# ----------------------------------------------------------------------------- HTTP
def _get(endpoint: str, csv: bool = False, **params):
    """Requête OpenF1 avec respect de la limite de débit et nouvelles tentatives."""
    global _last_request
    if csv:
        params["csv"] = "true"
    for attempt in range(5):
        wait = _MIN_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        try:
            r = _http.get(f"{BASE_URL}/{endpoint}", params=params, timeout=60)
        except requests.RequestException as exc:
            if attempt == 4:
                raise DataUnavailableError(f"OpenF1 injoignable ({exc}).")
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("Retry-After", 2 * (attempt + 1))))
            continue
        if r.status_code == 404:  # OpenF1 répond 404 quand il n'y a aucune donnée
            return pd.DataFrame() if csv else []
        if r.status_code != 200:
            raise DataUnavailableError(f"OpenF1 a répondu {r.status_code} pour {endpoint}.")
        if csv:
            text = r.text.strip()
            return pd.read_csv(io.StringIO(text)) if text else pd.DataFrame()
        data = r.json()
        if isinstance(data, dict):  # message d'erreur
            raise DataUnavailableError(f"OpenF1 : {data.get('detail') or data}")
        return data
    raise DataUnavailableError(f"OpenF1 indisponible pour {endpoint} (trop de requêtes).")


def _frame(endpoint: str, **params) -> pd.DataFrame:
    return pd.DataFrame(_get(endpoint, **params))


def _utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, format="ISO8601", errors="coerce")


# ----------------------------------------------------------------------------- calendrier
@lru_cache(maxsize=16)
def _meetings(year: int) -> pd.DataFrame:
    df = _frame("meetings", year=year)
    if df.empty:
        return df
    df = df[~df["meeting_name"].str.contains("Testing", case=False, na=False)].copy()
    df["start"] = _utc(df["date_start"])
    return df.sort_values("start")


def event_names(year: int) -> list[str]:
    """Grands Prix déjà commencés (les données n'existent qu'après la session)."""
    if year < FIRST_YEAR:
        return []
    df = _meetings(year)
    if df.empty:
        return []
    past = df[df["start"] <= pd.Timestamp.now(tz="UTC")]
    return past["meeting_name"].tolist()


@lru_cache(maxsize=128)
def _sessions(year: int, event: str) -> pd.DataFrame:
    meetings = _meetings(year)
    row = meetings[meetings["meeting_name"] == event]
    if row.empty:
        raise DataUnavailableError(f"Grand Prix introuvable : {year} {event}.")
    df = _frame("sessions", meeting_key=int(row["meeting_key"].iloc[0]))
    if df.empty:
        return df
    df["code"] = df["session_name"].map(SESSION_CODES)
    df["start"] = _utc(df["date_start"])
    df["end"] = _utc(df["date_end"])
    return df.dropna(subset=["code"]).sort_values("start")


def session_codes(year: int, event: str) -> list[str]:
    df = _sessions(year, event)
    now = pd.Timestamp.now(tz="UTC")
    return df[df["start"] <= now]["code"].tolist()


# ----------------------------------------------------------------------------- nettoyage
def _track_status_intervals(rc: pd.DataFrame, t0: pd.Timestamp) -> list[dict]:
    """Périodes SC (4), VSC (6/7) et drapeau rouge (5), d'après la direction de course."""
    if rc.empty:
        return []
    rc = rc.copy()
    rc["t"] = (_utc(rc["date"]) - t0).dt.total_seconds()
    rc = rc.sort_values("t")
    intervals, current = [], None

    def close(t):
        nonlocal current
        if current is not None:
            current["end"] = t
            intervals.append(current)
            current = None

    for m in rc.itertuples(index=False):
        msg = str(getattr(m, "message", "") or "").upper()
        flag = str(getattr(m, "flag", "") or "").upper()
        scope = str(getattr(m, "scope", "") or "").upper()
        if flag == "RED" and scope == "TRACK":
            close(m.t)
            current = {"status": "5", "start": m.t, "message": msg}
        elif "VIRTUAL SAFETY CAR DEPLOYED" in msg:
            close(m.t)
            current = {"status": "6", "start": m.t, "message": msg}
        elif "VIRTUAL SAFETY CAR ENDING" in msg:
            close(m.t)
            current = {"status": "7", "start": m.t, "message": msg}
        elif "SAFETY CAR DEPLOYED" in msg:
            close(m.t)
            current = {"status": "4", "start": m.t, "message": msg}
        elif scope == "TRACK" and flag in ("GREEN", "CLEAR", "CHEQUERED"):
            close(m.t)
    if current is not None:
        close(float(rc["t"].max()) + 3600)
    return intervals


_DELETED = re.compile(r"CAR (\d+) .*?DELETED.*?LAP (\d+)")


def _deleted_laps(rc: pd.DataFrame) -> set[tuple[int, int]]:
    out = set()
    if rc.empty:
        return out
    for msg in rc["message"].dropna().astype(str):
        m = _DELETED.search(msg.upper())
        if m and "REINSTATED" not in msg.upper():
            out.add((int(m.group(1)), int(m.group(2))))
    return out


def _assign_stints(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    laps = laps.copy()
    laps["Compound"], laps["Stint"], laps["TyreLife"], laps["FreshTyre"] = "UNKNOWN", np.nan, np.nan, False
    if stints.empty:
        return laps
    stints = stints.sort_values(["driver_number", "stint_number"])
    for num, g in stints.groupby("driver_number"):
        idx = laps.index[laps["_num"] == num]
        for i in idx:
            lap = laps.at[i, "LapNumber"]
            # dernier relais couvrant ce tour (lap_end < lap_start = relais vide, ex. drapeau rouge)
            cand = g[(g["lap_start"] <= lap) & ((g["lap_end"] >= lap) | g["lap_end"].isna())]
            if cand.empty:
                cand = g[g["lap_start"] <= lap].tail(1)
            if cand.empty:
                continue
            s = cand.iloc[-1]
            age = s["tyre_age_at_start"] if pd.notna(s["tyre_age_at_start"]) else 0
            laps.at[i, "Compound"] = str(s["compound"] or "UNKNOWN").upper()
            laps.at[i, "Stint"] = float(s["stint_number"])
            laps.at[i, "TyreLife"] = float(age + lap - s["lap_start"] + 1)
            laps.at[i, "FreshTyre"] = bool(age == 0)
    return laps


def _positions_at(pos: pd.DataFrame, laps: pd.DataFrame, t0: pd.Timestamp) -> pd.Series:
    out = pd.Series(np.nan, index=laps.index)
    if pos.empty:
        return out
    pos = pos.copy()
    pos["t"] = (_utc(pos["date"]) - t0).dt.total_seconds()
    for num, g in pos.sort_values("t").groupby("driver_number"):
        idx = laps.index[laps["_num"] == num]
        ends = laps.loc[idx, "LapEnd"].to_numpy(float)
        k = np.searchsorted(g["t"].to_numpy(float), ends, side="right") - 1
        vals = np.where(k >= 0, g["position"].to_numpy(float)[np.clip(k, 0, None)], np.nan)
        out.loc[idx] = vals
    return out


def build_laps(raw: pd.DataFrame, stints: pd.DataFrame, rc: pd.DataFrame, pos: pd.DataFrame,
               t0: pd.Timestamp, code_of: dict, team_of: dict, race_like: bool) -> tuple[pd.DataFrame, list]:
    if raw.empty:
        raise DataUnavailableError("Aucun tour disponible pour cette session.")
    df = pd.DataFrame({
        "_num": raw["driver_number"].astype(int),
        "LapNumber": raw["lap_number"].astype(int),
        "LapStart": (_utc(raw["date_start"]) - t0).dt.total_seconds(),
        "LapTime": pd.to_numeric(raw["lap_duration"], errors="coerce"),
        "Sector1": pd.to_numeric(raw["duration_sector_1"], errors="coerce"),
        "Sector2": pd.to_numeric(raw["duration_sector_2"], errors="coerce"),
        "Sector3": pd.to_numeric(raw["duration_sector_3"], errors="coerce"),
        "PitOut": raw["is_pit_out_lap"].fillna(False).astype(bool),
    })
    df = df[df["_num"].isin(code_of)].sort_values(["_num", "LapNumber"]).reset_index(drop=True)
    df["Driver"] = df["_num"].map(code_of)
    df["Team"] = df["_num"].map(team_of)
    nxt_start = df.groupby("_num")["LapStart"].shift(-1)
    df["LapEnd"] = df["LapStart"] + df["LapTime"]
    df["LapEnd"] = df["LapEnd"].fillna(nxt_start)
    # tour d'entrée aux stands = tour suivi d'un tour de sortie
    df["PitIn"] = df.groupby("_num")["PitOut"].shift(-1).eq(True)

    intervals = _track_status_intervals(rc, t0)
    statuses = []
    for s, e in zip(df["LapStart"], df["LapEnd"]):
        codes = "".join(sorted({iv["status"] for iv in intervals
                                if np.isfinite(s) and np.isfinite(e) and iv["start"] < e and iv["end"] > s}))
        statuses.append("1" + codes if codes else "1")
    df["TrackStatus"] = statuses

    deleted = _deleted_laps(rc)
    df["Deleted"] = [(n, lap) in deleted for n, lap in zip(df["_num"], df["LapNumber"])]
    df = _assign_stints(df, stints)
    df["Position"] = _positions_at(pos, df, t0) if race_like else np.nan

    valid = df[df["LapTime"].notna() & ~df["Deleted"] & ~df["PitIn"] & ~df["PitOut"]]
    df["IsPersonalBest"] = False
    if not valid.empty:
        df.loc[valid.groupby("Driver")["LapTime"].idxmin(), "IsPersonalBest"] = True
    status_rows = [{"time": iv["start"], "status": iv["status"], "message": iv["message"]} for iv in intervals]
    return df[LAP_COLUMNS + ["_num"]], status_rows


def build_driver_telemetry(car: pd.DataFrame, loc: pd.DataFrame, t0: pd.Timestamp) -> pd.DataFrame:
    """Fusionne données voiture et positions X/Y (interpolées sur l'horloge des données voiture)."""
    if car.empty:
        return pd.DataFrame()
    t = (_utc(car["date"]) - t0).dt.total_seconds()
    tel = pd.DataFrame({
        "SessionTime": t,
        "Speed": pd.to_numeric(car["speed"], errors="coerce"),
        "RPM": pd.to_numeric(car["rpm"], errors="coerce"),
        "Gear": pd.to_numeric(car["n_gear"], errors="coerce"),
        "Throttle": pd.to_numeric(car["throttle"], errors="coerce").clip(0, 100),
        "Brake": (pd.to_numeric(car["brake"], errors="coerce") > 0).astype(float),
        "DRS": _normalize_drs(car["drs"]),
    }).dropna(subset=["SessionTime"]).sort_values("SessionTime")
    tel["X"], tel["Y"] = np.nan, np.nan
    if not loc.empty:
        lt = (_utc(loc["date"]) - t0).dt.total_seconds().to_numpy(float)
        x, y = pd.to_numeric(loc["x"], errors="coerce").to_numpy(float), pd.to_numeric(loc["y"], errors="coerce").to_numpy(float)
        ok = np.isfinite(lt) & np.isfinite(x) & np.isfinite(y) & ~((x == 0) & (y == 0))  # 0,0 = voiture au garage
        if ok.sum() >= 2:
            order = np.argsort(lt[ok])
            lt, x, y = lt[ok][order], x[ok][order], y[ok][order]
            tel["X"] = np.interp(tel["SessionTime"], lt, x) / 10.0  # 1/10 m → m
            tel["Y"] = np.interp(tel["SessionTime"], lt, y) / 10.0
    return tel.interpolate(limit_direction="both")


def auto_rotation(tel: pd.DataFrame) -> float:
    """Angle (degrés) qui place l'axe principal du circuit à l'horizontale (pas d'infos circuit dans OpenF1)."""
    xy = tel[["X", "Y"]].dropna().to_numpy(float)
    if len(xy) < 10:
        return 0.0
    xy = xy - xy.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov(xy.T))
    main = vecs[:, -1]
    return float(-np.degrees(np.arctan2(main[1], main[0])))


# ----------------------------------------------------------------------------- chargement
def load_session(key: SessionKey, progress=None) -> SessionData:
    def step(msg: str) -> None:
        log.info("%s — %s", key.slug(), msg)
        if progress:
            progress(msg)

    year = int(key.year)
    if year < FIRST_YEAR:
        raise DataUnavailableError(f"OpenF1 ne fournit la télémétrie que depuis {FIRST_YEAR}.")
    sessions = _sessions(year, key.event)
    row = sessions[sessions["code"] == key.session]
    if row.empty:
        raise DataUnavailableError(f"Session introuvable : {year} {key.event} {key.session}.")
    srow = row.iloc[0]
    sk = int(srow["session_key"])
    t0 = srow["start"]

    step("Pilotes, tours et pneus…")
    drivers_raw = _frame("drivers", session_key=sk)
    if drivers_raw.empty:
        raise DataUnavailableError("Aucun pilote pour cette session (données pas encore publiées ?).")
    drivers_raw = drivers_raw.drop_duplicates("driver_number")
    results_raw = _frame("session_result", session_key=sk)
    laps_raw = _frame("laps", session_key=sk)
    stints = _frame("stints", session_key=sk)
    rc = _frame("race_control", session_key=sk)
    race_like = key.session in ("R", "S")
    pos = _frame("position", session_key=sk) if race_like else pd.DataFrame()
    weather_raw = _frame("weather", session_key=sk)

    # ordre : classement de la session
    order = {}
    if not results_raw.empty and "position" in results_raw:
        for r in results_raw.itertuples(index=False):
            order[int(r.driver_number)] = r.position if pd.notna(r.position) else 99
    drivers_raw["_ord"] = drivers_raw["driver_number"].map(lambda n: order.get(int(n), 99))
    drivers_raw = drivers_raw.sort_values(["_ord", "driver_number"])

    drivers, teammate_count, code_of, team_of = [], {}, {}, {}
    for r in drivers_raw.itertuples(index=False):
        num = int(r.driver_number)
        code = str(r.name_acronym or num)
        team = str(r.team_name or "?")
        idx = teammate_count.get(team, 0)
        teammate_count[team] = idx + 1
        code_of[num], team_of[num] = code, team
        drivers.append({"code": code, "name": str(r.full_name or code).title(), "team": team,
                        "number": str(num), "team_color": _hex(r.team_colour), "teammate_index": idx})

    laps, status_rows = build_laps(laps_raw, stints, rc, pos, t0, code_of, team_of, race_like)

    tel_frames = []
    nums = [n for n in code_of if (laps["_num"] == n).any()]
    for i, num in enumerate(nums, start=1):
        code = code_of[num]
        step(f"Télémétrie {code} ({i}/{len(nums)})…")
        try:
            car = _get("car_data", csv=True, session_key=sk, driver_number=num)
            loc = _get("location", csv=True, session_key=sk, driver_number=num)
        except DataUnavailableError as exc:
            log.warning("Télémétrie absente pour %s : %s", code, exc)
            continue
        tel = build_driver_telemetry(car, loc, t0)
        if tel.empty:
            log.warning("Télémétrie absente pour %s", code)
            continue
        part = split_laps(tel, laps[laps["_num"] == num], code)
        if not part.empty:
            tel_frames.append(part)
    telemetry = (pd.concat(tel_frames, ignore_index=True) if tel_frames
                 else pd.DataFrame(columns=TELEMETRY_COLUMNS))
    laps = laps.drop(columns="_num")

    weather = pd.DataFrame(columns=WEATHER_COLUMNS)
    if not weather_raw.empty:
        weather = pd.DataFrame({
            "Time": (_utc(weather_raw["date"]) - t0).dt.total_seconds(),
            "AirTemp": weather_raw["air_temperature"], "TrackTemp": weather_raw["track_temperature"],
            "Humidity": weather_raw["humidity"], "Rainfall": pd.to_numeric(weather_raw["rainfall"]) > 0,
            "WindSpeed": weather_raw["wind_speed"],
        })[WEATHER_COLUMNS].sort_values("Time")

    res = pd.DataFrame(columns=RESULT_COLUMNS)
    if not results_raw.empty:
        def status(r):
            for flag, label in (("dsq", "Disqualifié"), ("dns", "Non partant"), ("dnf", "Abandon")):
                if bool(getattr(r, flag, False)):
                    return label
            return "Classé"
        grid = {}
        if race_like:
            g = _frame("starting_grid", session_key=sk)
            if not g.empty:
                grid = dict(zip(g["driver_number"].astype(int), g["position"]))
        res = pd.DataFrame({
            "Driver": [code_of.get(int(n), str(n)) for n in results_raw["driver_number"]],
            "Position": pd.to_numeric(results_raw["position"], errors="coerce"),
            "GridPosition": [grid.get(int(n), np.nan) for n in results_raw["driver_number"]],
            "Status": [status(r) for r in results_raw.itertuples(index=False)],
            "Points": pd.to_numeric(results_raw.get("points", 0), errors="coerce"),
        })[RESULT_COLUMNS]

    meta = {
        "year": year, "event": key.event, "session_name": str(srow["session_name"]),
        "circuit": str(srow.get("circuit_short_name", "")), "country": str(srow.get("country_name", "")),
        "date": str(t0), "drivers": drivers, "rotation": 0.0, "corners": [],
        "track_status": status_rows, "source": "openf1",
    }
    if not telemetry.empty:
        timed = laps.dropna(subset=["LapTime"])[["Driver", "LapNumber"]]
        lengths = telemetry.merge(timed, on=["Driver", "LapNumber"]).groupby(["Driver", "LapNumber"])["Distance"].max()
        if not lengths.empty:
            meta["track_length"] = float(lengths.median())
        meta["rotation"] = auto_rotation(telemetry[telemetry["Driver"] == telemetry["Driver"].iloc[0]])
    return SessionData(key=key, meta=meta, laps=laps.reset_index(drop=True), telemetry=telemetry,
                       weather=weather, results=res)
