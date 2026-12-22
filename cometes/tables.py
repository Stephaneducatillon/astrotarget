"""Tableaux affichés dans l'interface et exportés en CSV."""
import csv
from datetime import timedelta

from .calcul import datetime_de_jd, format_ad, format_dec

COLONNES_PASSAGES = ("Nuit du", "Instant (TU)", "Astre", "Événement", "Hauteur", "Azimut",
                     "AD J2000", "Déc J2000", "Magnitude", "H. Soleil", "H. Lune")
COLONNES_EPHEM = ("Instant (TU)", "AD J2000", "Déc J2000", "r (ua)", "Δ (ua)",
                  "Élongation", "Magnitude", "Lune")


def _mag(m):
    return "" if m != m else f"{m:.1f}"


def _evenement(p):
    if p["astre"] == "comète":
        return "méridien" if p["niveau"] is None else f"{p['niveau']}° en {p['evenement']}"
    if p["niveau"] == -0.833:
        return "lever" if p["evenement"] == "montée" else "coucher"
    return f"{p['niveau']:.0f}° en {p['evenement']}"


def passages(res, astre=None):
    """Hauteur, azimut, AD et déclinaison sont toujours ceux de la comète."""
    return [(res.dates[p["nuit"]].isoformat(),
             f"{datetime_de_jd(p['jd']) + timedelta(milliseconds=500):%Y-%m-%d %H:%M:%S}",
             p["astre"], _evenement(p), f"{p['hauteur']:.1f}".replace("-0.0", "0.0"), f"{p['azimut']:.1f}",
             format_ad(p["ad"]), format_dec(p["dec"]), _mag(p["mag"]),
             f"{p['h_soleil']:.1f}", f"{p['h_lune']:.1f}")
            for p in res.passages if astre in (None, p["astre"])]


def ephemeride(res):
    c, m = res.centre, res.grille_jd.shape[1] // 2
    return [(f"{datetime_de_jd(res.grille_jd[k, m]) + timedelta(seconds=1):%Y-%m-%d %H:%M}",
             format_ad(c["ad2000"][k]),
             format_dec(c["dec2000"][k]), f"{c['r'][k]:.4f}", f"{c['delta'][k]:.4f}",
             f"{c['elongation'][k]:.1f}", _mag(c["mag"][k]), f"{100*res.lune_eclairee[k]:.0f}%")
            for k in range(len(res.dates))]


def ecrire_csv(chemin, colonnes, lignes):
    """CSV pour Excel français : point-virgule et marque UTF-8."""
    with open(chemin, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(colonnes)
        w.writerows(lignes)
