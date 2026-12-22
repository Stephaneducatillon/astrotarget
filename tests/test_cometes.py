"""Tests hors ligne. Valeurs de référence : JPL Horizons, lues le 2026-12-22."""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cometes import jpl, lieux, tables  # noqa: E402
from cometes.calcul import (Elements, Site, calculer, comete, hauteur_azimut,  # noqa: E402
                            position_orbitale)
from cometes.graphique import tracer  # noqa: E402

PRISCHES = Site("Prisches", 50.0795, 3.7711)


# Éléments osculateurs de 19P au 2029-01-30.
BORRELLY = Elements(
    "19P/Borrelly", q=1.309951336766843, e=0.6370979151533626, i=29.2866609026464,
    noeud=74.19199076251677, peri=352.0074430410679, tp=2462117.363700402,
    epoque=2462166.5, m1=9.9, k1=14.0)
# JD UT, AD et Déc J2000, hauteur sans réfraction à Prisches, magnitude totale.
HORIZONS = [
    (2462106.5, 39.44767, -13.15591, 20.076509, 9.668),
    (2462136.5, 37.13543, 25.42353, 34.392747, 10.162),
    (2462166.5, 49.50416, 46.55915, 37.549095, 11.565),
    (2462196.5, 73.55414, 54.52961, 39.301553, 13.044),
    (2462226.5, 101.54184, 54.42352, 38.44109, 14.427),
]


@pytest.fixture(autouse=True)
def donnees_temporaires(tmp_path, monkeypatch):
    monkeypatch.setenv("COMETES_DONNEES", str(tmp_path))


@pytest.fixture(scope="module")
def resultat():
    return calculer(BORRELLY, PRISCHES, date(2028, 12, 1), date(2029, 4, 1))


@pytest.mark.parametrize("jd,ad,dec,hauteur,mag", HORIZONS)
def test_accord_avec_horizons(jd, ad, dec, hauteur, mag):
    t = np.array([jd])
    c = comete(BORRELLY, t)
    assert c["ad2000"][0] == pytest.approx(ad, abs=0.03)
    assert c["dec2000"][0] == pytest.approx(dec, abs=0.03)
    assert hauteur_azimut(c["ad"], c["dec"], t, PRISCHES)[0][0] == pytest.approx(hauteur, abs=0.03)
    assert c["mag"][0] == pytest.approx(mag, abs=0.05)


@pytest.mark.parametrize("e", [0.05, 0.64, 0.99999, 1.0, 1.00001, 3.3])
def test_kepler_reste_sur_la_conique(e):
    dt = np.array([-90000.0, -200, 0, 0.5, 300, 90000])
    x, y = position_orbitale(0.7, e, dt)
    r = np.hypot(x, y)
    assert np.allclose(r, 0.7 * (1 + e) - e * x, rtol=1e-9)
    assert (x[2], y[2]) == (pytest.approx(0.7), 0)


def test_kepler_continu_autour_de_la_parabole():
    a, b = (np.array(position_orbitale(0.7, e, 150.0)) for e in (1 - 1e-9, 1 + 1e-9))
    assert np.allclose(a, b, atol=1e-7)


def test_instants_d_iso_hauteur(resultat):
    pts = [p for p in resultat.passages if p["astre"] == "comète"]
    iso = [p for p in pts if p["niveau"] is not None]
    assert {p["niveau"] for p in iso} == set(range(0, 90, 10))
    assert max(abs(p["hauteur"] - p["niveau"]) for p in iso) < 1e-3
    # Au méridien la hauteur vaut 90 - |lat - déc| et l'azimut est nord ou sud.
    for p in (p for p in pts if p["evenement"] == "méridien"):
        assert min(abs(p["azimut"] - a) for a in (0, 180, 360)) < 0.2


@pytest.mark.parametrize("lat,lon", [(-24.6, -70.4), (69.6, 18.9), (90, 0), (-17.5, -149.6), (35, 179)])
def test_autres_sites(lat, lon):
    res = calculer(BORRELLY, Site("x", lat, lon), date(2028, 12, 1), date(2029, 1, 10))
    # Le centre du graphique est le minuit local : Soleil au plus bas.
    if abs(lat) < 60:
        bas = res.h_soleil.argmin(axis=1) / 12
        assert np.all(np.abs(bas - 12) < 1)
    tracer(res).canvas.draw()


def test_sans_magnitude_et_nom_long():
    el = Elements("C/2014 UN271 (Bernardinelli-Bernstein-Un-Nom-Interminable)", 1, 1, 30, 40, 50,
                  2462117.0, 2462117.0)
    res = calculer(el, PRISCHES, date(2028, 12, 1), date(2028, 12, 3))
    tracer(res, "Observatoire au nom particulièrement long pour ce cartouche").canvas.draw()
    assert tables.ephemeride(res)[0][6] == ""


def test_csv(resultat, tmp_path):
    f = tmp_path / "x.csv"
    tables.ecrire_csv(f, tables.COLONNES_PASSAGES, tables.passages(resultat))
    lignes = f.read_text(encoding="utf-8-sig").splitlines()
    assert len(lignes) == len(resultat.passages) + 1 and lignes[0].startswith("Nuit du;")


def _com(nom, pdes, **k):
    return dict(spkid=1, pdes=pdes, full_name=nom, epoch=2459286.5, q=1.306, e=0.638, i=29.3,
                om=74.3, w=351.9, tp=2459612.27, M1=9.9, K1=14.0, soln_date=None) | k


def test_recherche():
    liste = [_com("19P/Borrelly", "19P"), _com("119P/Parker-Hartley", "119P"),
             _com("C/2026 X2 (Liao-Gao)", "2026 X2"), _com("C/2026 X2-B (Liao-Gao)", "2026 X2-B")]
    nb = lambda t: [c["full_name"] for c in jpl.rechercher(liste, t)]
    assert nb("19p") == ["19P/Borrelly"]
    assert nb("C/2026 X2") == ["C/2026 X2 (Liao-Gao)"]
    assert len(nb("liao")) == 2 and nb("") == []


def test_hors_ligne_utilise_la_copie_puis_sbdb(monkeypatch):
    champs = list(jpl.CHAMPS)
    c = _com("  19P/Borrelly", "19P")
    monkeypatch.setattr(jpl, "_get", lambda *a: {"fields": champs, "data": [[c[k] for k in champs]]})
    assert jpl.catalogue()[0][0]["full_name"] == "19P/Borrelly"

    def panne(*a):
        raise jpl.ErreurJPL("panne")
    monkeypatch.setattr(jpl, "_get", panne)
    cometes, _, avert = jpl.catalogue(forcer=True)
    assert len(cometes) == 1 and "copie locale" in avert
    el, avert = jpl.elements_osculateurs(cometes[0], date(2029, 1, 30))
    assert el.source == "JPL SBDB" and "précision réduite" in avert


def test_suivi_des_solutions():
    c = _com("19P/Borrelly", "19P")
    assert len(jpl.suivre(c)) == len(jpl.suivre(c)) == 1
    assert len(jpl.suivre(dict(c, q=1.307))) == 2


def test_coordonnees_directes():
    s, = lieux.chercher("-24.6, -70.4")
    assert (s.lat, s.lon) == (-24.6, -70.4)
    with pytest.raises(lieux.ErreurLieu):
        lieux.chercher("95, 3")
