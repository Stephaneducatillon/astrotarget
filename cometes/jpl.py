"""Éléments orbitaux du JPL : catalogue SBDB et éléments osculateurs Horizons."""
from __future__ import annotations

import time
from dataclasses import asdict
from datetime import date
from types import SimpleNamespace

import numpy as np
import requests

from . import __version__, stockage
from .calcul import Elements, comete, jd_de_date

URL_CATALOGUE = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
URL_HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
ENTETES = {"User-Agent": f"DiagrammeCometes/{__version__}"}
CHAMPS = ("spkid", "pdes", "full_name", "epoch", "q", "e", "i", "om", "w", "tp",
          "M1", "K1", "soln_date")
VALIDITE_CATALOGUE = 24 * 3600
VALIDITE_ELEMENTS = 24 * 3600
# Volontairement large : les M1 du JPL sous-estiment souvent la comète entière
# (2P/Encke : M1 = 16), une limite à 12 ferait disparaître des cibles réelles.
MAG_LIMITE = 17.0


class ErreurJPL(Exception):
    pass


def _get(url, params):
    try:
        r = requests.get(url, params=params, headers=ENTETES, timeout=60)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError) as exc:
        raise ErreurJPL(f"Le JPL ne répond pas correctement : {exc}") from exc


def _nombre(v):
    return None if v in (None, "") else float(v)


# ─── Catalogue ───────────────────────────────────────────────────────────────
def catalogue(forcer=False):
    """(comètes, horodatage, avertissement). Actualisé au plus une fois par jour ;
    la dernière copie locale sert si le JPL est injoignable."""
    cache = stockage.lire("catalogue.json", None)
    if cache and not forcer and time.time() - cache["date"] < VALIDITE_CATALOGUE:
        return cache["cometes"], cache["date"], None
    try:
        rep = _get(URL_CATALOGUE, {"fields": ",".join(CHAMPS), "sb-kind": "c",
                                   "full-prec": "true"})
        cometes = _lire_catalogue(rep)
    except ErreurJPL as exc:
        if cache:
            return cache["cometes"], cache["date"], f"{exc} — copie locale utilisée."
        raise
    maintenant = time.time()
    stockage.ecrire("catalogue.json", {"date": maintenant, "cometes": cometes})
    return cometes, maintenant, None


def _lire_catalogue(rep):
    if "data" not in rep or "fields" not in rep:
        raise ErreurJPL(f"réponse SBDB inattendue ({rep.get('message', 'sans données')})")
    cometes = []
    for ligne in rep["data"]:
        c = dict(zip(rep["fields"], ligne))
        for k in ("epoch", "q", "e", "i", "om", "w", "tp", "M1", "K1"):
            c[k] = _nombre(c.get(k))
        if None in (c["q"], c["e"], c["i"], c["om"], c["w"], c["tp"]):
            continue
        c["full_name"] = c["full_name"].strip()
        cometes.append(c)
    return cometes


def elements_sbdb(c) -> Elements:
    return Elements(nom=c["full_name"], q=c["q"], e=c["e"], i=c["i"], noeud=c["om"],
                    peri=c["w"], tp=c["tp"], epoque=c["epoch"], m1=c["M1"], k1=c["K1"],
                    source="JPL SBDB")


def cometes_du_moment(cometes, jour: date, mag_limite=MAG_LIMITE):
    """Comètes plus brillantes que mag_limite au jour donné, triées par éclat."""
    # Les comètes disparues ou perdues (D/, X/) gardent un M1 mais plus d'éclat.
    choix = [c for c in cometes if c["M1"] is not None
             and not c["full_name"].startswith(("D/", "X/"))
             and "D/" not in c["full_name"].split("(")[0]]
    if not choix:
        return []
    col = lambda k: np.array([c[k] for c in choix], float)
    el = SimpleNamespace(q=col("q"), e=col("e"), i=col("i"), noeud=col("om"),
                         peri=col("w"), tp=col("tp"), m1=col("M1"),
                         k1=np.array([10.0 if c["K1"] is None else c["K1"] for c in choix]))
    eph = comete(el, np.full(len(choix), jd_de_date(jour)))
    ordre = [k for k in np.argsort(eph["mag"]) if eph["mag"][k] <= mag_limite]
    return [dict(choix[k], mag=float(eph["mag"][k]), elongation=float(eph["elongation"][k]))
            for k in ordre]


def rechercher(cometes, texte):
    """Recherche par désignation exacte d'abord, puis par fragment du nom."""
    t = " ".join(texte.lower().split())
    if not t:
        return []
    # « C/2026 X2 (Liao-Gao) » répond à C/2026 X2, 2026 X2 et au nom complet, mais
    # pas C/2026 X2-B, son fragment.
    exact = [c for c in cometes if t in (c["pdes"].lower(), c["full_name"].lower(),
                                         c["full_name"].lower().split(" (")[0])]
    return exact or [c for c in cometes if t in c["full_name"].lower()]


# ─── Éléments osculateurs ────────────────────────────────────────────────────
def elements_osculateurs(c, jour: date, forcer=False):
    """Éléments Horizons osculateurs au jour donné : (Elements, avertissement).

    Horizons intègre les perturbations planétaires jusqu'à cette date ; le modèle
    képlérien reste alors précis de part et d'autre. À défaut, éléments SBDB.
    """
    cle = f"{c['spkid']}@{jour.isoformat()}"
    cache = stockage.lire("elements.json", {})
    if not forcer and cle in cache and time.time() - cache[cle]["date"] < VALIDITE_ELEMENTS:
        return Elements(**cache[cle]["el"]), None
    jd = jd_de_date(jour)
    try:
        el = _horizons(c, jd)
    except ErreurJPL as exc:
        if cle in cache:
            return Elements(**cache[cle]["el"]), f"{exc} — derniers éléments locaux utilisés."
        el = elements_sbdb(c)
        ecart = abs(jd - el.epoque) / 365.25
        return el, (f"{exc} — éléments SBDB utilisés (époque à {ecart:.1f} an(s) "
                    "de la période : précision réduite).")
    limite = time.time() - 90 * 86400
    cache = {k: v for k, v in cache.items() if v["date"] > limite}
    cache[cle] = {"date": time.time(), "el": asdict(el)}
    stockage.ecrire("elements.json", cache)
    return el, None


def _horizons(c, jd) -> Elements:
    rep = _get(URL_HORIZONS, {
        "format": "json", "COMMAND": f"'DES={c['spkid']};CAP;'", "OBJ_DATA": "'NO'",
        "MAKE_EPHEM": "'YES'", "EPHEM_TYPE": "'ELEMENTS'", "CENTER": "'500@10'",
        "TLIST": f"'{jd}'", "REF_PLANE": "'ECLIPTIC'", "OUT_UNITS": "'AU-D'",
        "CSV_FORMAT": "'YES'"})
    texte = rep.get("result", "")
    if "$$SOE" not in texte:
        detail = rep.get("error") or " ".join(texte.split())[:200]
        raise ErreurJPL(f"Horizons n'a pas fourni d'éléments ({detail})")
    ligne = texte.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()[0]
    v = [x.strip() for x in ligne.split(",")]
    # JDTDB, date, EC, QR, IN, OM, W, Tp, N, MA, TA, A, AD, PR
    ec, qr, inc, om, w, tp = map(float, v[2:8])
    return Elements(nom=c["full_name"], q=qr, e=ec, i=inc, noeud=om, peri=w, tp=tp,
                    epoque=float(v[0]), m1=c["M1"], k1=c["K1"], source="JPL Horizons")


# ─── Suivi des solutions ─────────────────────────────────────────────────────
def suivre(c):
    """Mémorise chaque nouvelle solution orbitale du JPL ; renvoie l'historique."""
    histo = stockage.lire("historique.json", {})
    liste = histo.setdefault(str(c["spkid"]), [])
    garde = {k: c.get(k) for k in ("soln_date", "epoch", "q", "e", "i", "om", "w",
                                   "tp", "M1", "K1")}
    if not liste or {k: liste[-1].get(k) for k in garde} != garde:
        liste.append({"vu_le": date.today().isoformat(), **garde})
        stockage.ecrire("historique.json", histo)
    return liste
