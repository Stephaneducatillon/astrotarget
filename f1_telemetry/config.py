"""Configuration de l'application, lue uniquement depuis les variables d'environnement.

Aucun secret n'est écrit dans le code : le mot de passe est fourni par
l'hébergeur (variable d'environnement / secret de déploiement).
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "oui", "on"}


# --- Accès protégé (F6) -------------------------------------------------------
APP_USERNAME = os.environ.get("APP_USERNAME", "admin")
APP_PASSWORD = os.environ.get("APP_PASSWORD")  # obligatoire en production
# Désactive le mot de passe — à réserver au développement local.
ALLOW_NO_AUTH = _bool("ALLOW_NO_AUTH", False)
SECRET_KEY = os.environ.get("SECRET_KEY")

# --- Données -------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE_DIR / "storage" / "parquet"))
FASTF1_CACHE_DIR = Path(os.environ.get("FASTF1_CACHE_DIR", BASE_DIR / "storage" / "fastf1_cache"))
# Source des données : "openf1" (gratuit, depuis 2023) ou "fastf1" (depuis 2018, exige un
# abonnement F1 TV : variables F1_USERNAME / F1_PASSWORD). Par défaut : FastF1 si ces
# identifiants sont présents, sinon OpenF1.
DATA_SOURCE = os.environ.get("DATA_SOURCE") or ("fastf1" if os.environ.get("F1_USERNAME") else "openf1")
# Ajoute une session synthétique « Démo » (utile hors ligne et pour les tests).
DEMO_ENABLED = _bool("DEMO_ENABLED", True)
# Nombre de sessions gardées en mémoire vive.
MEMORY_CACHE_SIZE = int(os.environ.get("MEMORY_CACHE_SIZE", "3"))

# --- Interface -------------------------------------------------------------------
FIRST_TELEMETRY_YEAR = 2018 if DATA_SOURCE == "fastf1" else 2023
# Année affichée à l'ouverture (ex. "2025" ou "demo") ; par défaut la saison en cours.
DEFAULT_YEAR = os.environ.get("DEFAULT_YEAR")
MAX_COMPARED_DRIVERS = int(os.environ.get("MAX_COMPARED_DRIVERS", "3"))
MINISECTORS = int(os.environ.get("MINISECTORS", "25"))

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "7860"))
DEBUG = _bool("DEBUG", False)
