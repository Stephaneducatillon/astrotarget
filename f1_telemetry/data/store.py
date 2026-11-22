"""Stockage des sessions nettoyées en fichiers Parquet (un dossier par session)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from .model import SessionData, SessionKey

TABLES = ("laps", "telemetry", "weather", "results")
FORMAT_VERSION = 1


class ParquetStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, key: SessionKey) -> Path:
        return self.root / key.slug()

    def exists(self, key: SessionKey) -> bool:
        meta = self.path(key) / "meta.json"
        if not meta.exists():
            return False
        try:
            return json.loads(meta.read_text("utf-8")).get("format_version") == FORMAT_VERSION
        except (OSError, ValueError):
            return False

    def save(self, data: SessionData) -> Path:
        target = self.path(data.key)
        tmp = target.with_name(target.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        for table in TABLES:
            df: pd.DataFrame = getattr(data, table)
            df.reset_index(drop=True).to_parquet(tmp / f"{table}.parquet", index=False)
        meta = dict(data.meta)
        meta["format_version"] = FORMAT_VERSION
        meta["key"] = data.key.to_dict()
        (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, default=str), "utf-8")
        if target.exists():
            shutil.rmtree(target)
        tmp.rename(target)
        return target

    def load(self, key: SessionKey) -> SessionData:
        folder = self.path(key)
        meta = json.loads((folder / "meta.json").read_text("utf-8"))
        tables = {t: pd.read_parquet(folder / f"{t}.parquet") for t in TABLES}
        return SessionData(key=key, meta=meta, **tables)

    def size_bytes(self) -> int:
        if not self.root.exists():
            return 0
        return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())
