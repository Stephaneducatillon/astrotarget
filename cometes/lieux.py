"""Coordonnées géographiques d'un lieu désigné par son nom."""
import re

import requests

from . import __version__
from .calcul import Site

ENTETES = {"User-Agent": f"DiagrammeCometes/{__version__}"}
_COORD = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*°?\s*[,; ]\s*([+-]?\d+(?:\.\d+)?)\s*°?\s*$")


class ErreurLieu(Exception):
    pass


def chercher(texte):
    """Liste de Site possibles. Accepte aussi « 50.09, 3.78 »."""
    texte = texte.strip()
    if not texte:
        raise ErreurLieu("Indiquez un nom de lieu.")
    m = _COORD.match(texte)
    if m:
        lat, lon = float(m[1]), float(m[2])
        if abs(lat) > 90 or abs(lon) > 180:
            raise ErreurLieu("Coordonnées hors limites (latitude ±90°, longitude ±180°).")
        return [Site(f"{lat:.2f}°, {lon:.2f}°", lat, lon)]
    erreurs = 0
    for service in (_nominatim, _open_meteo):
        try:
            sites = service(texte)
        except (requests.RequestException, ValueError, KeyError):
            erreurs += 1
            continue
        if sites:
            return sites
    if erreurs == 2:
        raise ErreurLieu("Services de géolocalisation injoignables. Vérifiez la connexion, "
                         "ou saisissez « latitude, longitude ».")
    raise ErreurLieu(f"Lieu introuvable : {texte}")


def _json(url, params):
    r = requests.get(url, params=params, headers=ENTETES, timeout=20)
    r.raise_for_status()
    return r.json()


def _nominatim(texte):
    sites = []
    for x in _json("https://nominatim.openstreetmap.org/search",
                   {"q": texte, "format": "json", "limit": 6, "accept-language": "fr"}):
        parties = [p.strip() for p in x["display_name"].split(",")]
        s = Site(x.get("name") or parties[0], float(x["lat"]), float(x["lon"]),
                 ", ".join(parties[1:]))
        if all(abs(s.lat - a.lat) + abs(s.lon - a.lon) > 0.05 for a in sites):
            sites.append(s)
    return sites


def _open_meteo(texte):
    rep = _json("https://geocoding-api.open-meteo.com/v1/search",
                {"name": texte, "count": 6, "language": "fr"})
    return [Site(x["name"], x["latitude"], x["longitude"],
                 ", ".join(filter(None, (x.get("admin2"), x.get("admin1"), x.get("country")))))
            for x in rep.get("results", [])]
