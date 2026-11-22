import numpy as np
import pandas as pd
import pytest

from analysis import pace, strategy, telemetry
from data import demo_source
from data.colors import assign_driver_colors, teammate_shade
from data.fastf1_source import split_laps
from data.model import LAP_COLUMNS, TELEMETRY_COLUMNS, DataUnavailableError, SessionData, SessionKey


# ----------------------------------------------------------------------------- fabriques
def _lap_tel(driver, lap, speeds_kmh, length=1000.0, n=200):
    """Tour synthétique : vitesse donnée par morceaux le long de la distance."""
    d = np.linspace(0, length, n)
    v = np.interp(d, np.linspace(0, length, len(speeds_kmh)), speeds_kmh)
    dt = np.diff(d) / (((v[1:] + v[:-1]) / 2) / 3.6)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    return pd.DataFrame({
        "Driver": driver, "LapNumber": lap, "Time": t, "SessionTime": t, "Distance": d,
        "Speed": v, "RPM": 10000.0, "Gear": 6.0, "Throttle": 100.0, "Brake": 0.0, "DRS": 0.0,
        "X": d, "Y": 0.0,
    })[TELEMETRY_COLUMNS], float(t[-1])


def _session(tels):
    laps = []
    for tel, lt in tels:
        drv, lap = tel["Driver"].iloc[0], int(tel["LapNumber"].iloc[0])
        row = {c: None for c in LAP_COLUMNS}
        row.update(Driver=drv, Team="T", LapNumber=lap, LapTime=lt, Compound="SOFT", TyreLife=1.0,
                   FreshTyre=True, Stint=1, PitIn=False, PitOut=False, TrackStatus="1",
                   Position=1.0, Deleted=False, IsPersonalBest=True, LapStart=0.0, LapEnd=lt)
        laps.append(row)
    meta = {"drivers": [{"code": d, "name": d, "team": "T", "team_color": "#ff0000",
                         "teammate_index": i} for i, d in enumerate(sorted({r["Driver"] for r in laps}))]}
    return SessionData(SessionKey(2024, "Test", "Q"), meta, pd.DataFrame(laps)[LAP_COLUMNS],
                       pd.concat([t for t, _ in tels], ignore_index=True))


# ----------------------------------------------------------------------------- écart
def test_delta_ends_at_laptime_difference():
    a = _lap_tel("AAA", 1, [200, 200])
    b = _lap_tel("BBB", 1, [180, 180])
    comp = telemetry.compare_laps(_session([a, b]), [("AAA", None), ("BBB", None)])
    delta = comp["deltas"][1]
    assert comp["deltas"][0] == pytest.approx(np.zeros_like(delta))
    assert delta[0] == pytest.approx(0.0, abs=1e-9)
    assert delta[-1] == pytest.approx(b[1] - a[1], abs=1e-6)
    assert np.all(np.diff(delta) >= -1e-9)  # B plus lent partout : l'écart ne fait que croître


def test_delta_localises_time_loss():
    # B identique à A sur la première moitié, plus lent ensuite
    a = _lap_tel("AAA", 1, [200, 200, 200, 200], n=401)
    b = _lap_tel("BBB", 1, [200, 200, 150, 150], n=401)
    comp = telemetry.compare_laps(_session([a, b]), [("AAA", None), ("BBB", None)])
    d, delta = comp["distance"], comp["deltas"][1]
    assert abs(np.interp(300, d, delta)) < 0.05
    assert np.interp(1000, d, delta) > 1.0
    mini = comp["minisectors"]
    assert mini["fastest"][-1] == 0  # A le plus rapide en fin de tour


def test_comparison_is_by_distance_with_different_lap_lengths():
    # même pilote, trajectoire 1 % plus longue : normalisation sur la longueur moyenne
    a = _lap_tel("AAA", 1, [200, 200], length=1000)
    b = _lap_tel("BBB", 1, [200, 200], length=1010)
    comp = telemetry.compare_laps(_session([a, b]), [("AAA", None), ("BBB", None)])
    assert comp["length"] == pytest.approx(1005)
    assert comp["deltas"][1][-1] == pytest.approx(b[1] - a[1], abs=1e-6)


def test_missing_telemetry_is_reported_clearly():
    a = _lap_tel("AAA", 1, [200, 200])
    data = _session([a])
    with pytest.raises(DataUnavailableError):
        telemetry.compare_laps(data, [("ZZZ", None)])
    comp = telemetry.compare_laps(data, [("AAA", None), ("ZZZ", None)])
    assert len(comp["traces"]) == 1 and comp["warnings"]


def test_format_laptime():
    assert telemetry.format_laptime(83.4567) == "1:23.457"
    assert telemetry.format_laptime(59.1) == "59.100"
    assert telemetry.format_laptime(float("nan")) == "—"


def test_split_laps_resets_distance_and_hits_boundaries():
    t = np.arange(0, 20.01, 0.27)
    tel = pd.DataFrame({"SessionTime": t, "Speed": 360.0, "RPM": 1.0, "Throttle": 100.0,
                        "X": t, "Y": t, "Gear": 7.0, "Brake": 0.0, "DRS": 0.0})
    laps = pd.DataFrame({"LapNumber": [1, 2], "LapStart": [0.0, 10.0], "LapEnd": [10.0, 20.0]})
    out = split_laps(tel, laps, "AAA")
    for lap in (1, 2):
        g = out[out["LapNumber"] == lap]
        assert g["Time"].iloc[0] == 0 and g["Time"].iloc[-1] == pytest.approx(10.0)
        assert g["Distance"].iloc[0] == 0
        assert g["Distance"].iloc[-1] == pytest.approx(1000.0)  # 100 m/s × 10 s


# ----------------------------------------------------------------------------- rythme
@pytest.fixture(scope="module")
def race():
    data = demo_source.build_session("R")
    assign_driver_colors(data.meta)
    return data


def test_pace_hides_sc_pit_and_first_lap_by_default(race):
    df = pace.pace_laps(race.laps)
    assert not (df["LapNumber"] == 1).any()
    assert not df["TrackStatus"].str.contains("4").any()
    assert not (df["PitIn"] | df["PitOut"]).any()
    everything = pace.pace_laps(race.laps, hide=[])
    assert len(everything) == race.laps["LapTime"].notna().sum()


def test_pace_classification_vsc():
    laps = pd.DataFrame({"LapNumber": [1, 2, 3, 4], "LapTime": [90, 80, 95, 80.5],
                         "TrackStatus": ["1", "1", "16", "1"], "PitIn": False, "PitOut": False})
    c = pace.classify_laps(laps)
    assert c["is_sc"].tolist() == [False, False, True, False]


def test_stint_summary(race):
    df = pace.pace_laps(race.laps, drivers=["DEL"])
    summary = pace.stint_summary(df)
    assert summary["Stint"].tolist() == [1, 2, 3]
    assert summary["Compound"].tolist() == ["SOFT", "MEDIUM", "SOFT"]
    s3 = df[df["Stint"] == 3]["LapTime"]
    assert summary.iloc[2]["Mean"] == pytest.approx(s3.mean())
    assert summary.iloc[0]["Deg"] > 0  # les pneus se dégradent


def test_strategy(race):
    st = strategy.stints(race.laps)
    del_st = st[st["Driver"] == "DEL"]
    assert del_st["Laps"].sum() == 30
    stops = strategy.pit_stops(race.laps)
    assert stops[stops["Driver"] == "DEL"]["Lap"].tolist() == [8, 19]
    pos = strategy.positions(race.laps)
    assert pos.shape == (30, 6)
    assert sorted(pos.loc[30].tolist()) == [1, 2, 3, 4, 5, 6]
    assert strategy.driver_order(race)[0] == race.results.iloc[0]["Driver"]


def test_teammate_colors_differ(race):
    reds = [d["color"] for d in race.drivers if d["team"] == "Scuderia Rossa"]
    assert len(set(reds)) == 2
    assert teammate_shade("#ffffff") != "#ffffff"


def test_demo_quali_comparison(race):
    data = demo_source.build_session("Q")
    assign_driver_colors(data.meta)
    comp = telemetry.compare_laps(data, [("ARN", None), ("CAR", None), ("FAY", None)])
    laps = data.laps.set_index(["Driver", "LapNumber"])["LapTime"]
    for trace, delta in zip(comp["traces"], comp["deltas"]):
        expected = laps[(trace.driver, trace.lap)] - laps[("ARN", comp["traces"][0].lap)]
        assert delta[-1] == pytest.approx(expected, abs=0.01)
