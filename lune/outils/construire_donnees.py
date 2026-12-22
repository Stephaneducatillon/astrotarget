"""Génère js/donnees.js (nomenclature UAI + cartes de référence).

Usage : python construire_donnees.py nomenclature.kml albedo.jpg relief.jpg

- nomenclature.kml : MOON_nomenclature_center_pts.kmz (USGS / UAI) décompressé
  https://asc-planetarynames-data.s3.us-west-2.amazonaws.com/MOON_nomenclature_center_pts.kmz
- albedo.jpg, relief.jpg : cartes équirectangulaires centrées sur la longitude 0
  (mosaïque LROC WAC et altimétrie LOLA, NASA ; copies dans le paquet npm r3f-globe,
  example/multiple-globes/imgs/lunar_surface.jpg et lunar_bumpmap.jpg)
"""
import base64
import html
import io
import json
import re
import sys
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

FR = {
    "Mare Australe": "Mer Australe", "Mare Spumans": "Mer de l'Écume",
    "Mare Humboldtianum": "Mer de Humboldt", "Mare Marginis": "Mer Marginale",
    "Mare Fecunditatis": "Mer de la Fécondité", "Mare Humorum": "Mer des Humeurs",
    "Mare Nectaris": "Mer du Nectar", "Mare Serenitatis": "Mer de la Sérénité",
    "Mare Smythii": "Mer de Smyth", "Mare Anguis": "Mer du Serpent",
    "Mare Insularum": "Mer des Îles", "Mare Cognitum": "Mer de la Connaissance",
    "Mare Crisium": "Mer des Crises", "Mare Tranquillitatis": "Mer de la Tranquillité",
    "Mare Undarum": "Mer des Ondes", "Mare Nubium": "Mer des Nuées",
    "Mare Orientale": "Mer Orientale", "Mare Vaporum": "Mer des Vapeurs",
    "Mare Frigoris": "Mer du Froid", "Mare Imbrium": "Mer des Pluies",
    "Oceanus Procellarum": "Océan des Tempêtes",
    "Lacus Spei": "Lac de l'Espérance", "Lacus Bonitatis": "Lac de la Bonté",
    "Lacus Gaudii": "Lac de la Joie", "Lacus Hiemalis": "Lac de l'Hiver",
    "Lacus Lenitatis": "Lac de la Douceur", "Lacus Tenebrarum": "Lac des Ténèbres",
    "Lacus Veris": "Lac du Printemps", "Lacus Somniorum": "Lac des Songes",
    "Lacus Timoris": "Lac de la Peur", "Lacus Perseverantiae": "Lac de la Persévérance",
    "Lacus Aestatis": "Lac de l'Été", "Lacus Autumni": "Lac de l'Automne",
    "Lacus Doloris": "Lac de la Douleur", "Lacus Excellentiae": "Lac de l'Excellence",
    "Lacus Felicitatis": "Lac de la Félicité", "Lacus Mortis": "Lac de la Mort",
    "Lacus Odii": "Lac de la Haine", "Lacus Temporis": "Lac du Temps",
    "Sinus Lunicus": "Golfe de Lunik", "Sinus Aestuum": "Golfe des Chaleurs",
    "Sinus Roris": "Golfe de la Rosée", "Sinus Successus": "Golfe du Succès",
    "Sinus Viscositatis": "Golfe de la Viscosité", "Sinus Medii": "Golfe du Centre",
    "Sinus Amoris": "Golfe de l'Amour", "Sinus Asperitatis": "Golfe des Aspérités",
    "Sinus Concordiae": "Golfe de la Concorde", "Sinus Fidei": "Golfe de la Confiance",
    "Sinus Honoris": "Golfe de l'Honneur", "Sinus Iridum": "Golfe des Iris",
    "Palus Somni": "Marais du Sommeil", "Palus Epidemiarum": "Marais des Épidémies",
    "Palus Putredinis": "Marais de la Putréfaction",
    "Montes Haemus": "Monts Haemus", "Montes Harbinger": "Monts Harbinger",
    "Montes Pyrenaeus": "Monts Pyrénées", "Montes Jura": "Monts Jura",
    "Montes Secchi": "Monts Secchi", "Mont Blanc": "Mont Blanc",
    "Montes Recti": "Monts Droits", "Montes Carpatus": "Monts Carpates",
    "Montes Caucasus": "Monts Caucase", "Montes Teneriffe": "Monts Ténériffe",
    "Montes Spitzbergen": "Monts Spitzberg", "Montes Taurus": "Monts Taurus",
    "Montes Agricola": "Monts Agricola", "Montes Archimedes": "Monts Archimède",
    "Montes Riphaeus": "Monts Riphées", "Montes Cordillera": "Monts Cordillère",
    "Montes Apenninus": "Monts Apennins", "Montes Rook": "Monts Rook",
    "Montes Alpes": "Alpes lunaires",
    "Vallis Alpes": "Vallée des Alpes", "Rupes Altai": "Falaise de l'Altaï",
    "Rupes Recta": "Mur Droit",
}
PREFIXES = {"Mons ": "Mont ", "Promontorium ": "Cap ", "Vallis ": "Vallée ",
            "Rupes ": "Falaise "}
# mer/lac/golfe/marais -> M, montagnes et caps -> H, cratères -> C, autres reliefs -> R
GROUPE = {"ME": "M", "OC": "M", "LC": "M", "SI": "M", "PA": "M", "PL": "M", "AL": "M",
          "MO": "H", "PR": "H", "AA": "C",
          "VA": "R", "RU": "R", "RI": "R", "CA": "R", "DO": "R"}


def francais(nom):
    if nom in FR:
        return FR[nom]
    for lat, fr in PREFIXES.items():
        if nom.startswith(lat):
            return fr + nom[len(lat):]
    return ""


def nomenclature(kml):
    out = []
    for bloc in Path(kml).read_text(encoding="utf-8").split("<Placemark")[1:]:
        d = {k: html.unescape(v) for k, v in re.findall(r'name="(\w+)">([^<]*)<', bloc)}
        nom = html.unescape(re.search(r"<name>([^<]*)", bloc)[1]).strip()
        groupe = GROUPE.get(d["code"])
        lon = (float(d["center_lon"]) + 180) % 360 - 180
        if not groupe or abs(lon) > 100:
            continue
        # le nom ASCII n'est conservé que s'il diffère : il sert au PDF et à la recherche
        ascii_ = d["clean_name"].strip()
        out.append([nom, francais(nom), groupe, round(float(d["center_lat"]), 2),
                    round(lon, 2), round(float(d["diameter"]), 1),
                    ascii_ if ascii_ != nom else ""])
    out.sort(key=lambda r: -r[5])
    return out


def carte(chemin):
    """Face visible (longitudes -110 à +110), 1024 px pour 360 degrés."""
    im = Image.open(chemin).convert("L").resize((1152, 576), Image.LANCZOS)
    im = im.crop((224, 0, 928, 576))  # 3,2 px par degré
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


if __name__ == "__main__":
    kml, albedo, relief = sys.argv[1:4]
    noms = nomenclature(kml)
    lignes = ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in noms)
    sortie = Path(__file__).resolve().parent.parent / "js" / "donnees.js"
    sortie.write_text(
        "// Fichier généré par outils/construire_donnees.py — ne pas modifier à la main.\n"
        "// [nom UAI, nom français, groupe, latitude, longitude est, diamètre km, nom ASCII]\n"
        f"const FORMATIONS = [\n{lignes}\n];\n"
        "// Cartes équirectangulaires, longitudes -110 à +110, 3,2 px par degré (NASA LRO).\n"
        f'const CARTE_ALBEDO = "{carte(albedo)}";\n'
        f'const CARTE_RELIEF = "{carte(relief)}";\n',
        encoding="utf-8")
    print(len(noms), "formations,", sortie.stat().st_size // 1024, "Ko")
