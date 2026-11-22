"""Session synthétique « Démo » : circuit, pilotes et écuries fictifs.

Elle permet d'utiliser et de tester l'application sans accès aux serveurs F1.
Les profils de vitesse sont calculés à partir de la courbure d'un circuit
imaginaire (adhérence latérale, accélération et freinage limités).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import (
    LAP_COLUMNS, RESULT_COLUMNS, TELEMETRY_COLUMNS, WEATHER_COLUMNS,
    SessionData, SessionKey,
)

DEMO_YEAR = "demo"
DEMO_EVENT = "Grand Prix de Démo"
DEMO_SESSIONS = {"Q": "Qualifications", "R": "Course"}

TEAMS = [
    ("Scuderia Rossa", "#E8002D", [("ARN", "Arnaud Martin", 7), ("BEL", "Bella Costa", 17)]),
    ("Arancia Racing", "#FF8000", [("CAR", "Carl Dupuis", 4), ("DEL", "Delia Novak", 21)]),
    ("Turquoise GP", "#27F4D2", [("EST", "Esteban Ruiz", 9), ("FAY", "Faye Lindqvist", 33)]),
]

TRACK_LENGTH = 5200.0
N_POINTS = 2600
SAMPLE_DT = 0.25  # 4 Hz, comme les données voiture réelles


# ----------------------------------------------------------------------------- circuit
def _circuit() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    theta = np.linspace(0, 2 * np.pi, N_POINTS, endpoint=False)
    r = (1 + 0.25 * np.sin(2 * theta) + 0.18 * np.cos(3 * theta + 0.5) + 0.15 * np.sin(5 * theta + 1.0)
         + 0.10 * np.cos(7 * theta + 2.0) + 0.08 * np.sin(9 * theta + 0.3))
    x, y = r * np.cos(theta), r * np.sin(theta)
    seg = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0]))
    scale = TRACK_LENGTH / seg.sum()
    x, y, seg = x * scale, y * scale, seg * scale
    dist = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    # courbure (dérivées périodiques)
    dx, dy = np.gradient(np.r_[x[-2:], x, x[:2]]), np.gradient(np.r_[y[-2:], y, y[:2]])
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    dx, dy, ddx, ddy = dx[2:-2], dy[2:-2], ddx[2:-2], ddy[2:-2]
    kappa = np.abs(dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)
    kappa = np.convolve(np.r_[kappa[-5:], kappa, kappa[:5]], np.ones(11) / 11, mode="same")[5:-5]
    return x, y, dist, kappa


X, Y, DIST, KAPPA = _circuit()
DS = np.diff(DIST, append=TRACK_LENGTH)


def _speed_profile(grip: np.ndarray, power: float, brake: float, vmax: float = 92.0) -> np.ndarray:
    """Vitesse (m/s) en chaque point du circuit pour une voiture donnée."""
    v_corner = np.minimum(np.sqrt(grip / np.maximum(KAPPA, 1e-6)), vmax)
    v = v_corner.copy()
    n = len(v)
    for _ in range(2):  # deux tours pour boucler proprement
        for i in range(n):
            j = (i + 1) % n
            acc = power * max(0.05, 1 - v[i] / vmax)
            v[j] = min(v_corner[j], np.sqrt(v[i] ** 2 + 2 * acc * DS[i]))
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            v[i] = min(v[i], np.sqrt(v[j] ** 2 + 2 * brake * DS[i]))
    return v


def _channels(v: np.ndarray) -> dict[str, np.ndarray]:
    dv = np.diff(v, append=v[0])
    throttle = np.where(dv > 0.02, 100.0, np.where(dv < -0.05, 0.0, 62.0))
    brake = (dv < -0.05).astype(float)
    kmh = v * 3.6
    edges = np.array([0, 85, 125, 160, 195, 230, 265, 300, 1e9])
    gear = np.clip(np.searchsorted(edges, kmh, side="right"), 1, 8).astype(float)
    lo, hi = edges[gear.astype(int) - 1], np.minimum(edges[gear.astype(int)], 340)
    rpm = 9800 + 2400 * np.clip((kmh - lo) / np.maximum(hi - lo, 1), 0, 1)
    # zone DRS : la plus longue portion à fond
    full = throttle == 100
    best, cur, best_end = 0, 0, 0
    for i, f in enumerate(np.r_[full, full]):
        cur = cur + 1 if f else 0
        if cur > best:
            best, best_end = cur, i
    drs_zone = np.zeros(len(v), dtype=bool)
    for i in range(best_end - best + int(best * 0.15), best_end + 1):
        drs_zone[i % len(v)] = True
    return {"Throttle": throttle, "Brake": brake, "Gear": gear, "RPM": rpm, "DRSZone": drs_zone}


class _Car:
    def __init__(self, code: str, rng: np.random.Generator, strength: float):
        phase = rng.uniform(0, 2 * np.pi)
        local = 1 + 0.012 * np.sin(2 * np.pi * DIST / TRACK_LENGTH * 3 + phase)
        self.code = code
        grip = 38.0 * (1 + strength * 0.035 + rng.normal(0, 0.004)) * local
        power = 13.5 * (1 + strength * 0.03 + rng.normal(0, 0.006))
        brake = 46.0 * (1 + rng.normal(0, 0.02))
        self.v = _speed_profile(grip, power, brake)
        self.ch = _channels(self.v)
        self.ideal = float(np.sum(DS / self.v))


def _lap_telemetry(car: _Car, lap_time: float, lap_start: float, lap: int,
                   drs: bool, rng: np.random.Generator) -> pd.DataFrame:
    factor = car.ideal / lap_time
    v = car.v * factor * (1 + rng.normal(0, 0.003, len(car.v)))
    t_pts = np.concatenate([[0.0], np.cumsum(DS / v)])
    t_pts *= lap_time / t_pts[-1]
    d_pts = np.concatenate([DIST, [TRACK_LENGTH]])
    t = np.arange(0.0, lap_time, SAMPLE_DT)
    t = np.append(t, lap_time)
    d = np.interp(t, t_pts, d_pts)
    idx = np.clip(np.searchsorted(d_pts, d, side="right") - 1, 0, N_POINTS - 1)
    slow = factor < 0.9
    throttle = car.ch["Throttle"][idx] * (0.7 if slow else 1.0)
    drs_on = car.ch["DRSZone"][idx] & drs & (not slow)
    return pd.DataFrame({
        "Driver": car.code,
        "LapNumber": lap,
        "Time": t,
        "SessionTime": lap_start + t,
        "Distance": d,
        "Speed": np.interp(d, d_pts, np.r_[v, v[0]]) * 3.6,
        "RPM": car.ch["RPM"][idx],
        "Gear": car.ch["Gear"][idx],
        "Throttle": throttle,
        "Brake": car.ch["Brake"][idx] * (0 if slow and rng.random() < 0.3 else 1),
        "DRS": drs_on.astype(float),
        "X": np.interp(d, d_pts, np.r_[X, X[0]]) + rng.normal(0, 0.4, len(d)),
        "Y": np.interp(d, d_pts, np.r_[Y, Y[0]]) + rng.normal(0, 0.4, len(d)),
    })[TELEMETRY_COLUMNS]


def _meta(session: str) -> dict:
    drivers = []
    for team, color, pilots in TEAMS:
        for i, (code, name, number) in enumerate(pilots):
            drivers.append({"code": code, "name": name, "team": team, "number": str(number),
                            "team_color": color, "teammate_index": i})
    # virages : maxima locaux de courbure
    corners = []
    k = KAPPA
    for i in range(N_POINTS):
        if k[i] > 0.012 and k[i] == k[max(0, i - 60):i + 60].max():
            corners.append({"number": len(corners) + 1, "x": float(X[i]), "y": float(Y[i]),
                            "distance": float(DIST[i])})
    return {
        "year": DEMO_YEAR, "event": DEMO_EVENT, "session_name": DEMO_SESSIONS[session],
        "circuit": "Circuit imaginaire", "country": "Démo", "date": "2026-11-22",
        "drivers": drivers, "rotation": 0.0, "corners": corners, "source": "demo",
        "track_length": TRACK_LENGTH,
    }


def _weather(duration: float) -> pd.DataFrame:
    t = np.arange(0, duration + 60, 60.0)
    return pd.DataFrame({
        "Time": t, "AirTemp": 24 + 0.5 * np.sin(t / 900), "TrackTemp": 38 + 1.5 * np.sin(t / 1200),
        "Humidity": 52.0, "Rainfall": False, "WindSpeed": 2.1,
    })[WEATHER_COLUMNS]


def _lap_row(**kw) -> dict:
    row = {c: None for c in LAP_COLUMNS}
    row.update(kw)
    return row


def build_session(session: str = "R", seed: int = 2026) -> SessionData:
    if session not in DEMO_SESSIONS:
        raise ValueError(f"Session de démo inconnue : {session}")
    rng = np.random.default_rng(seed + (0 if session == "R" else 1))
    meta = _meta(session)
    strengths = {"ARN": 1.0, "BEL": 0.7, "CAR": 1.1, "DEL": 0.5, "EST": 0.2, "FAY": 0.0}
    cars = {d["code"]: _Car(d["code"], rng, strengths[d["code"]]) for d in meta["drivers"]}
    team_of = {d["code"]: d["team"] for d in meta["drivers"]}
    laps, tels = [], []

    if session == "Q":
        t0 = 0.0
        best = {}
        for k, (code, car) in enumerate(cars.items()):
            start = 120.0 + k * 40
            plan = [("out", 1.35), ("fly", 1.0 + abs(rng.normal(0.004, 0.003))),
                    ("cool", 1.25), ("fly", 1.0 + abs(rng.normal(0.002, 0.002))), ("in", 1.3)]
            for n, (kind, mult) in enumerate(plan, start=1):
                lt = car.ideal * mult
                tels.append(_lap_telemetry(car, lt, start, n, kind == "fly", rng))
                s = np.array([0.31, 0.37, 0.32]) * lt
                laps.append(_lap_row(Driver=code, Team=team_of[code], LapNumber=n, LapTime=lt,
                                     Sector1=s[0], Sector2=s[1], Sector3=s[2], Compound="SOFT",
                                     TyreLife=float(n), FreshTyre=True, Stint=1,
                                     PitIn=kind == "in", PitOut=kind == "out", TrackStatus="1",
                                     Position=None, Deleted=False, IsPersonalBest=False,
                                     LapStart=start, LapEnd=start + lt))
                if kind == "fly":
                    best[code] = min(best.get(code, 1e9), lt)
                start += lt
            t0 = max(t0, start)
        ranking = sorted(best, key=best.get)
        results = pd.DataFrame({"Driver": ranking, "Position": range(1, len(ranking) + 1),
                                "GridPosition": np.nan, "Status": "Finished", "Points": 0.0})
        duration = t0
    else:
        n_laps, sc_laps = 30, {12, 13, 14}
        offsets = {"SOFT": 0.0, "MEDIUM": 0.35, "HARD": 0.7}
        deg = {"SOFT": 0.09, "MEDIUM": 0.055, "HARD": 0.03}
        strategies = {
            "ARN": [("MEDIUM", 13), ("HARD", 30)], "BEL": [("SOFT", 9), ("HARD", 30)],
            "CAR": [("MEDIUM", 12), ("HARD", 30)], "DEL": [("SOFT", 8), ("MEDIUM", 19), ("SOFT", 30)],
            "EST": [("HARD", 17), ("MEDIUM", 30)], "FAY": [("SOFT", 13), ("HARD", 30)],
        }
        grid = ["CAR", "ARN", "BEL", "DEL", "FAY", "EST"]
        total = {c: grid.index(c) * 0.25 for c in cars}
        rows_by_lap = {}
        for code, car in cars.items():
            stint, life, t = 1, 1, total[code]
            plan = strategies[code]
            for lap in range(1, n_laps + 1):
                compound, stint_end = plan[stint - 1]
                lt = car.ideal + 2.0 + (n_laps - lap) * 0.035 + offsets[compound] + deg[compound] * life
                lt += rng.normal(0, 0.12)
                status = "1"
                if lap == 1:
                    lt += 4.5 + grid.index(code) * 0.3
                if lap in sc_laps:
                    lt *= 1.38
                    status = "4"
                pit_in = lap == stint_end and lap < n_laps
                pit_out = lap > 1 and lap - 1 == plan[stint - 2][1] if stint > 1 else False
                if pit_in:
                    lt += 2.5
                if pit_out:
                    lt += 19.0 if lap - 1 not in sc_laps else 11.0
                rows_by_lap.setdefault(lap, []).append(code)
                laps.append(_lap_row(Driver=code, Team=team_of[code], LapNumber=lap, LapTime=lt,
                                     Sector1=lt * 0.31, Sector2=lt * 0.37, Sector3=lt * 0.32,
                                     Compound=compound, TyreLife=float(life),
                                     FreshTyre=True, Stint=stint, PitIn=pit_in, PitOut=pit_out,
                                     TrackStatus=status, Position=None, Deleted=False,
                                     IsPersonalBest=False, LapStart=t, LapEnd=t + lt))
                tels.append(_lap_telemetry(car, lt, t, lap, lap not in sc_laps and lap > 2, rng))
                t += lt
                life += 1
                if pit_in:
                    stint, life = stint + 1, 1
        lap_df = pd.DataFrame(laps)
        lap_df["Position"] = lap_df.groupby("LapNumber")["LapEnd"].rank(method="first").astype(float)
        laps = lap_df.to_dict("records")
        last = lap_df[lap_df["LapNumber"] == n_laps].sort_values("Position")
        points = [25, 18, 15, 12, 10, 8]
        results = pd.DataFrame({
            "Driver": last["Driver"].tolist(), "Position": range(1, len(last) + 1),
            "GridPosition": [grid.index(c) + 1 for c in last["Driver"]], "Status": "Finished",
            "Points": [float(p) for p in points[:len(last)]],
        })
        duration = float(lap_df["LapEnd"].max())

    laps_df = pd.DataFrame(laps)[LAP_COLUMNS]
    _mark_personal_best(laps_df)
    tel_df = pd.concat(tels, ignore_index=True)
    return SessionData(key=SessionKey(DEMO_YEAR, DEMO_EVENT, session), meta=meta,
                       laps=laps_df, telemetry=tel_df, weather=_weather(duration),
                       results=results[RESULT_COLUMNS])


def _mark_personal_best(laps: pd.DataFrame) -> None:
    valid = laps[~laps["PitIn"].astype(bool) & ~laps["PitOut"].astype(bool) & (laps["TrackStatus"] == "1")]
    idx = valid.groupby("Driver")["LapTime"].idxmin()
    laps["IsPersonalBest"] = False
    laps.loc[idx, "IsPersonalBest"] = True
