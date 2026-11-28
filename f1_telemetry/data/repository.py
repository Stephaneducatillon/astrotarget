"""Point d'entrée unique des données : mémoire → Parquet → source (FastF1 ou démo)."""
from __future__ import annotations

import datetime as dt
import logging
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import config

from . import demo_source
from .colors import assign_driver_colors
from .model import SESSION_LABELS, DataUnavailableError, SessionData, SessionKey
from .store import ParquetStore

log = logging.getLogger(__name__)


class Repository:
    def __init__(self, data_dir: Path = config.DATA_DIR, cache_dir: Path = config.FASTF1_CACHE_DIR,
                 memory_size: int = config.MEMORY_CACHE_SIZE, demo: bool = config.DEMO_ENABLED):
        self.store = ParquetStore(data_dir)
        self.cache_dir = Path(cache_dir)
        self.memory_size = memory_size
        self.demo = demo
        self._memory: OrderedDict[SessionKey, SessionData] = OrderedDict()
        self._lock = threading.Lock()
        self._loading: dict[SessionKey, threading.Lock] = {}
        self._fastf1_ready = False
        self.source_name = config.DATA_SOURCE

    # ------------------------------------------------------------------ calendrier
    def years(self) -> list[int | str]:
        current = dt.date.today().year
        years: list[int | str] = list(range(current, config.FIRST_TELEMETRY_YEAR - 1, -1))
        return years + (["demo"] if self.demo else [])

    def events(self, year: int | str) -> list[str]:
        if year == demo_source.DEMO_YEAR:
            return [demo_source.DEMO_EVENT]
        try:
            self._ensure_fastf1()
            return _cached_events(int(year))
        except Exception as exc:  # noqa: BLE001 — hors ligne : on se rabat sur le stockage local
            log.warning("Calendrier %s indisponible (%s), lecture du stockage local", year, exc)
            return self._stored_children(year)

    def sessions(self, year: int | str, event: str) -> list[str]:
        if year == demo_source.DEMO_YEAR:
            return list(demo_source.DEMO_SESSIONS)
        try:
            self._ensure_fastf1()
            return _cached_sessions(int(year), event)
        except Exception as exc:  # noqa: BLE001
            log.warning("Sessions %s %s indisponibles (%s)", year, event, exc)
            return ["Q", "R"]

    def _stored_children(self, year) -> list[str]:
        folder = self.store.root / str(year)
        if not folder.exists():
            return []
        names = []
        for meta in sorted(folder.glob("*/*/meta.json")):
            import json
            try:
                names.append(json.loads(meta.read_text("utf-8"))["key"]["event"])
            except (OSError, ValueError, KeyError):
                continue
        return sorted(set(names))

    # ------------------------------------------------------------------ sessions
    def is_cached(self, key: SessionKey) -> bool:
        return key in self._memory or self.store.exists(key)

    def get(self, key: SessionKey, progress=None) -> SessionData:
        with self._lock:
            if key in self._memory:
                self._memory.move_to_end(key)
                return self._memory[key]
            key_lock = self._loading.setdefault(key, threading.Lock())
        with key_lock:  # un seul chargement à la fois pour une même session
            with self._lock:
                if key in self._memory:
                    return self._memory[key]
            data = self._load(key, progress)
            assign_driver_colors(data.meta)
            with self._lock:
                self._memory[key] = data
                while len(self._memory) > self.memory_size:
                    self._memory.popitem(last=False)
            return data

    def _load(self, key: SessionKey, progress=None) -> SessionData:
        if key.year == demo_source.DEMO_YEAR:
            return demo_source.build_session(key.session)
        if self.store.exists(key):
            try:
                return self.store.load(key)
            except Exception as exc:  # noqa: BLE001 — fichier abîmé : on recharge
                log.warning("Parquet illisible pour %s (%s), rechargement", key.slug(), exc)
        self._ensure_fastf1()
        data = _source().load_session(key, progress=progress)
        if data.laps.empty:
            raise DataUnavailableError("Aucun tour exploitable pour cette session.")
        try:
            self.store.save(data)
        except OSError as exc:
            log.warning("Écriture Parquet impossible (%s)", exc)
        return data

    def _ensure_fastf1(self) -> None:
        if not self._fastf1_ready and self.source_name == "fastf1":
            from . import fastf1_source
            fastf1_source.enable_cache(self.cache_dir)
            self._fastf1_ready = True


def _source():
    if config.DATA_SOURCE == "fastf1":
        from . import fastf1_source
        return fastf1_source
    from . import openf1_source
    return openf1_source


@lru_cache(maxsize=32)
def _cached_events(year: int) -> list[str]:
    return _source().event_names(year)


@lru_cache(maxsize=256)
def _cached_sessions(year: int, event: str) -> list[str]:
    return _source().session_codes(year, event)


def session_label(code: str) -> str:
    return SESSION_LABELS.get(code, code)


_repo: Repository | None = None


def get_repository() -> Repository:
    global _repo
    if _repo is None:
        _repo = Repository()
    return _repo
