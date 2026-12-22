"""Sans argument : fenêtre. Avec --comete : tracé direct dans un fichier."""
import argparse
import sys
from dataclasses import replace
from datetime import date, timedelta


def main(argv=None):
    p = argparse.ArgumentParser(prog="cometes", description=__doc__)
    p.add_argument("--comete", help="désignation ou nom, ex. 19P")
    p.add_argument("--site", default="Prisches", help="nom de lieu ou « lat, lon »")
    p.add_argument("--du", type=date.fromisoformat, default=date.today())
    p.add_argument("--au", type=date.fromisoformat)
    p.add_argument("--m1", type=float, help="magnitude absolue (remplace celle du JPL)")
    p.add_argument("--k1", type=float, help="pente : m = M1 + 5 log Δ + K1 log r")
    p.add_argument("--observatoire", default="")
    p.add_argument("--logo", default="")
    p.add_argument("--image", default="diagramme.png", help="fichier .png, .pdf ou .svg")
    p.add_argument("--csv", help="fichier CSV des instants d'iso-hauteur")
    a = p.parse_args(argv)
    if not a.comete:
        from .interface import lancer
        return lancer()

    from . import jpl, lieux, tables
    from .calcul import calculer
    from .graphique import tracer
    fin = a.au or a.du + timedelta(days=120)
    try:
        cometes, _, avert = jpl.catalogue()
        trouvees = jpl.rechercher(cometes, a.comete)
        if len(trouvees) != 1:
            noms = ", ".join(c["full_name"] for c in trouvees[:10]) or "aucune"
            sys.exit(f"« {a.comete} » doit désigner une seule comète. Trouvées : {noms}")
        site = lieux.chercher(a.site)[0]
        el, avert2 = jpl.elements_osculateurs(trouvees[0], a.du + (fin - a.du) / 2)
        el = replace(el, m1=el.m1 if a.m1 is None else a.m1,
                     k1=el.k1 if a.k1 is None else a.k1)
        res = calculer(el, site, a.du, fin)
    except (jpl.ErreurJPL, lieux.ErreurLieu, ValueError) as exc:
        sys.exit(str(exc))
    for message in filter(None, (avert, avert2)):
        print(message, file=sys.stderr)
    tracer(res, a.observatoire, a.logo).savefig(a.image, dpi=200)
    if a.csv:
        tables.ecrire_csv(a.csv, tables.COLONNES_PASSAGES, tables.passages(res))


if __name__ == "__main__":
    main()
