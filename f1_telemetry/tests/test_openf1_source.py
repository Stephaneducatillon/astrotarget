"""Nettoyage OpenF1 sur des réponses simulées (sans réseau)."""
import numpy as np
import pandas as pd
import pytest

from data import openf1_source as of1

T0 = pd.Timestamp("2024-05-26T13:00:00Z")


def iso(s):
    return (T0 + pd.to_timedelta(float(s), unit="s")).isoformat()


def _laps():
    rows = []
    for num, base in ((16, 80.0), (81, 80.5)):
        t = 100.0
        for lap in range(1, 7):
            lt = base + (20 if lap == 4 else 0)
            rows.append({"driver_number": num, "lap_number": lap, "date_start": iso(t),
                         "lap_duration": None if lap == 1 else lt, "duration_sector_1": 25.0,
                         "duration_sector_2": 30.0, "duration_sector_3": 25.0,
                         "is_pit_out_lap": lap == 4})
            t += lt
    return pd.DataFrame(rows)


def _rc():
    return pd.DataFrame([
        {"date": iso(300), "category": "SafetyCar", "flag": None, "scope": "Track", "message": "SAFETY CAR DEPLOYED"},
        {"date": iso(420), "category": "Flag", "flag": "GREEN", "scope": "Track", "message": "TRACK CLEAR"},
        {"date": iso(600), "category": "Other", "flag": None, "scope": None,
         "message": "CAR 81 (PIA) TIME 1:20.500 DELETED - TRACK LIMITS AT TURN 10 LAP 6 15:10:00"},
    ])


def _stints():
    return pd.DataFrame([
        {"driver_number": 16, "stint_number": 1, "lap_start": 1, "lap_end": 0, "compound": "MEDIUM", "tyre_age_at_start": 0},
        {"driver_number": 16, "stint_number": 2, "lap_start": 1, "lap_end": 3, "compound": "SOFT", "tyre_age_at_start": 2},
        {"driver_number": 16, "stint_number": 3, "lap_start": 4, "lap_end": 6, "compound": "HARD", "tyre_age_at_start": 0},
        {"driver_number": 81, "stint_number": 1, "lap_start": 1, "lap_end": 6, "compound": "MEDIUM", "tyre_age_at_start": 0},
    ])


def _pos():
    return pd.DataFrame([
        {"date": iso(0), "driver_number": 16, "position": 1}, {"date": iso(0), "driver_number": 81, "position": 2},
        {"date": iso(400), "driver_number": 16, "position": 2}, {"date": iso(400), "driver_number": 81, "position": 1},
    ])


def test_build_laps():
    laps, status = of1.build_laps(_laps(), _stints(), _rc(), _pos(), T0, {16: "LEC", 81: "PIA"},
                                  {16: "Ferrari", 81: "McLaren"}, race_like=True)
    lec = laps[laps.Driver == "LEC"].set_index("LapNumber")
    # tour 1 sans durée : fin = début du tour 2
    assert lec.loc[1, "LapEnd"] == pytest.approx(lec.loc[2, "LapStart"])
    assert lec.loc[3, "PitIn"] and lec.loc[4, "PitOut"] and not lec.loc[2, "PitIn"]
    # relais vide (lap_end < lap_start) ignoré, usure cumulée
    assert lec.loc[1, "Compound"] == "SOFT" and lec.loc[1, "TyreLife"] == 3
    assert lec.loc[4, "Compound"] == "HARD" and lec.loc[4, "TyreLife"] == 1 and lec.loc[4, "Stint"] == 3
    # safety car entre 300 et 420 s
    sc = laps[laps.TrackStatus.str.contains("4")]
    assert len(sc) and all((sc.LapStart < 420) & (sc.LapEnd > 300))
    assert status[0]["status"] == "4"
    pia = laps[laps.Driver == "PIA"].set_index("LapNumber")
    assert pia.loc[6, "Deleted"] and not pia.loc[6, "IsPersonalBest"]
    assert lec.loc[1, "Position"] == 1 and lec.loc[6, "Position"] == 2
    assert laps.groupby("Driver")["IsPersonalBest"].sum().tolist() == [1, 1]


def test_red_flag_and_vsc():
    rc = pd.DataFrame([
        {"date": iso(10), "flag": "RED", "scope": "Track", "message": "RED FLAG"},
        {"date": iso(50), "flag": "CLEAR", "scope": "Track", "message": "TRACK CLEAR"},
        {"date": iso(70), "flag": None, "scope": None, "message": "VIRTUAL SAFETY CAR DEPLOYED"},
        {"date": iso(90), "flag": None, "scope": None, "message": "VIRTUAL SAFETY CAR ENDING"},
        {"date": iso(95), "flag": "GREEN", "scope": "Track", "message": "GREEN LIGHT"},
    ])
    iv = of1._track_status_intervals(rc, T0)
    assert [(i["status"], i["start"], i["end"]) for i in iv] == [("5", 10, 50), ("6", 70, 90), ("7", 90, 95)]


def test_driver_telemetry_merge_ignores_garage_positions():
    car = pd.DataFrame({"date": [iso(t) for t in np.arange(0, 10, 0.25)], "speed": 200, "rpm": 10000,
                        "n_gear": 7, "throttle": 100, "brake": [0, 100] * 20, "drs": 12})
    loc = pd.DataFrame({"date": [iso(t) for t in np.arange(0, 10, 0.27)], "x": 0, "y": 0})
    loc.loc[5:, "x"] = np.arange(len(loc) - 5) * 10.0
    loc.loc[5:, "y"] = 5.0
    tel = of1.build_driver_telemetry(car, loc, T0)
    assert set(tel["Brake"]) == {0.0, 1.0} and set(tel["DRS"]) == {1.0}
    assert (tel["Y"] == 0.5).all()  # positions 0,0 (garage) exclues, 1/10 m → m


def test_auto_rotation_makes_track_horizontal():
    t = np.linspace(0, 2 * np.pi, 200)
    x, y = 1000 * np.cos(t), 200 * np.sin(t)
    a = np.deg2rad(40)
    tel = pd.DataFrame({"X": x * np.cos(a) - y * np.sin(a), "Y": x * np.sin(a) + y * np.cos(a)})
    rot = of1.auto_rotation(tel)
    assert abs(((rot + 40) + 90) % 180 - 90) < 1
