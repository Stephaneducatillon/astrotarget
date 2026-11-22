"""Test du nettoyage FastF1 avec une fausse session (sans accès réseau)."""
import types

import numpy as np
import pandas as pd
import pytest

from data import fastf1_source
from data.model import LAP_COLUMNS, TELEMETRY_COLUMNS, DataUnavailableError, SessionKey
from data.store import ParquetStore


class FakeTel(pd.DataFrame):
    def merge_channels(self, other):
        merged = pd.merge_asof(pd.DataFrame(self).sort_values("SessionTime"),
                               pd.DataFrame(other).sort_values("SessionTime"), on="SessionTime")
        return merged


def _fake_session(with_tel_for=("VER", "NOR")):
    td = lambda s: pd.to_timedelta(s, unit="s")  # noqa: E731
    laps = []
    for drv, base in (("VER", 80.0), ("NOR", 80.3)):
        start = 100.0
        for lap in (1, 2, 3):
            lt = base + (5 if lap == 1 else 0)
            laps.append({
                "Driver": drv, "Team": "Red Bull Racing" if drv == "VER" else "McLaren",
                "LapNumber": float(lap), "LapTime": td(lt), "Sector1Time": td(lt * .3),
                "Sector2Time": td(lt * .4), "Sector3Time": td(lt * .3), "Compound": "SOFT",
                "TyreLife": float(lap), "FreshTyre": True, "Stint": 1.0,
                "PitInTime": td(start + lt) if lap == 3 else pd.NaT,
                "PitOutTime": td(start) if lap == 1 else pd.NaT,
                "TrackStatus": "1", "Position": np.nan, "Deleted": False, "IsPersonalBest": lap == 2,
                "LapStartTime": pd.NaT if lap == 1 else td(start), "Time": td(start + lt),
            })
            start += lt
    laps = pd.DataFrame(laps)

    car, pos = {}, {}
    for num in ("1", "4"):
        t = np.arange(90, 400, 0.25)
        car[num] = FakeTel({"SessionTime": td(t), "Speed": 250.0, "RPM": 11000.0, "nGear": 7,
                            "Throttle": 100.0, "Brake": False, "DRS": 12})
        pos[num] = FakeTel({"SessionTime": td(t + 0.1), "X": np.cos(t) * 1000, "Y": np.sin(t) * 1000})
    numbers = {"VER": "1", "NOR": "4"}
    car = {numbers[d]: car[numbers[d]] for d in with_tel_for}
    pos = {numbers[d]: pos[numbers[d]] for d in with_tel_for}

    results = pd.DataFrame({
        "Abbreviation": ["VER", "NOR"], "FullName": ["Max Verstappen", "Lando Norris"],
        "TeamName": ["Red Bull Racing", "McLaren"], "DriverNumber": ["1", "4"],
        "TeamColor": ["3671C6", "FF8000"], "Position": [1.0, 2.0], "GridPosition": [0.0, 0.0],
        "Status": ["", ""], "Points": [0.0, 0.0],
    })
    weather = pd.DataFrame({"Time": td([0, 60]), "AirTemp": [20, 21], "TrackTemp": [30, 31],
                            "Humidity": [50, 50], "Rainfall": [False, False], "WindSpeed": [1, 1]})
    s = types.SimpleNamespace(
        laps=laps, car_data=car, pos_data=pos, results=results, weather_data=weather,
        name="Qualifying", event={"Location": "Monaco", "Country": "Monaco"}, date="2024-05-25",
        track_status=pd.DataFrame({"Time": td([0]), "Status": ["1"], "Message": ["AllClear"]}),
    )
    s.load = lambda **kw: None

    def circuit_info():
        raise RuntimeError("pas d'infos circuit")
    s.get_circuit_info = circuit_info
    return s


@pytest.fixture
def fake_ff1(monkeypatch):
    holder = {}

    def install(session):
        fake = types.SimpleNamespace(get_session=lambda *a, **k: session)
        monkeypatch.setattr(fastf1_source, "_fastf1", lambda: fake)
        holder["s"] = session
    return install


def test_load_session_normalises(fake_ff1, tmp_path):
    fake_ff1(_fake_session())
    data = fastf1_source.load_session(SessionKey(2024, "Monaco Grand Prix", "Q"))
    assert list(data.laps.columns) == LAP_COLUMNS
    assert list(data.telemetry.columns) == TELEMETRY_COLUMNS
    assert data.laps["LapTime"].dtype.kind == "f"
    # premier tour sans LapStartTime : reconstitué depuis la fin du tour
    first = data.laps[(data.laps.Driver == "VER") & (data.laps.LapNumber == 1)].iloc[0]
    assert first["LapStart"] == pytest.approx(100.0)
    assert data.laps["PitOut"].sum() == 2 and data.laps["PitIn"].sum() == 2
    tel = data.lap_telemetry("VER", 2)
    assert tel["Distance"].iloc[0] == 0
    assert tel["Distance"].iloc[-1] == pytest.approx(250 / 3.6 * 80.0, rel=1e-6)
    assert set(tel["DRS"].unique()) == {1.0}
    assert data.meta["drivers"][0]["team_color"] == "#3671C6"
    # aller-retour Parquet
    store = ParquetStore(tmp_path)
    store.save(data)
    assert store.exists(data.key)
    back = store.load(data.key)
    pd.testing.assert_frame_equal(back.laps, data.laps.reset_index(drop=True), check_dtype=False)
    assert len(back.telemetry) == len(data.telemetry)


def test_missing_driver_telemetry_is_tolerated(fake_ff1):
    fake_ff1(_fake_session(with_tel_for=("VER",)))
    data = fastf1_source.load_session(SessionKey(2024, "Monaco Grand Prix", "Q"))
    assert data.has_telemetry("VER") and not data.has_telemetry("NOR")


def test_empty_laps_raise_clear_error(fake_ff1):
    s = _fake_session()
    s.laps = s.laps.iloc[0:0]
    fake_ff1(s)
    with pytest.raises(DataUnavailableError):
        fastf1_source.load_session(SessionKey(2024, "Monaco Grand Prix", "Q"))
