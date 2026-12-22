"""Dossier de données local (cache JPL, réglages, historique)."""
import json
import os
from pathlib import Path


def dossier() -> Path:
    base = os.environ.get("APPDATA") or Path.home() / ".local" / "share"
    d = Path(os.environ.get("COMETES_DONNEES") or Path(base) / "DiagrammeCometes")
    d.mkdir(parents=True, exist_ok=True)
    return d


def lire(nom, defaut):
    try:
        return json.loads((dossier() / nom).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return defaut


def ecrire(nom, donnees):
    cible = dossier() / nom
    tmp = cible.with_suffix(".tmp")
    tmp.write_text(json.dumps(donnees, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cible)
