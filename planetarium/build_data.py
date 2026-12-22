"""Génère data.js pour le planétarium.

Sources : d3-celestial (étoiles, constellations, Voie lactée — licence BSD-3,
Olaf Frohn), catalogue Messier de astrotarget.py, modèle magnétique WMM.

Usage :
    npm pack d3-celestial && tar xzf d3-celestial-*.tgz
    pip install pygeomag numpy pillow scipy
    python build_data.py chemin/vers/package/data
"""
import ast
import base64
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw
from pygeomag import GeoMag
from scipy.ndimage import gaussian_filter, map_coordinates

ICI = Path(__file__).resolve().parent
SRC = Path(sys.argv[1])

NOMS_FR = {
    "Vega": "Véga", "Betelgeuse": "Bételgeuse", "Altair": "Altaïr", "Spica": "Spica (l'Épi)",
    "Aldebaran": "Aldébaran", "Regulus": "Régulus", "Polaris": "Étoile polaire",
    "Rigil Kentaurus": "Alpha du Centaure", "Achernar": "Achernar",
}
MESSIER_FR = {
    "M1": "Nébuleuse du Crabe", "M8": "Nébuleuse de la Lagune", "M11": "Amas du Canard sauvage",
    "M13": "Grand amas d'Hercule", "M16": "Nébuleuse de l'Aigle", "M17": "Nébuleuse Oméga",
    "M20": "Nébuleuse Trifide", "M27": "Nébuleuse de l'Haltère", "M31": "Galaxie d'Andromède",
    "M33": "Galaxie du Triangle", "M42": "Nébuleuse d'Orion", "M44": "Amas de la Crèche",
    "M45": "Les Pléiades", "M51": "Galaxie du Tourbillon", "M57": "Nébuleuse de la Lyre",
    "M63": "Galaxie du Tournesol", "M64": "Galaxie de l'Œil noir", "M81": "Galaxie de Bode",
    "M82": "Galaxie du Cigare", "M83": "Galaxie australe du Moulinet", "M97": "Nébuleuse du Hibou",
    "M101": "Galaxie du Moulinet", "M104": "Galaxie du Sombrero",
}


def lire(nom):
    return json.loads((SRC / nom).read_text(encoding="utf-8"))["features"]


def etoiles():
    noms = json.loads((SRC / "starnames.json").read_text(encoding="utf-8"))
    out = []
    for f in lire("stars.6.json"):
        ra, dec = f["geometry"]["coordinates"]
        n = noms.get(str(f["id"]), {})
        bv = f["properties"]["bv"]
        ligne = [round(ra % 360, 3), round(dec, 3), f["properties"]["mag"],
                 round(float(bv), 2) if bv not in ("", None) else 0.5,
                 n.get("c", ""), n.get("bayer") or n.get("flam") or "",
                 NOMS_FR.get(n.get("name", ""), n.get("name", ""))]
        while ligne[-1] == "":
            ligne.pop()
        out.append(ligne)
    return sorted(out, key=lambda e: e[2])


def constellations():
    lignes = {}
    for f in lire("constellations.lines.json"):
        lignes.setdefault(f["id"], []).extend(
            [[round(x % 360, 2), round(y, 2)] for x, y in seg] for seg in f["geometry"]["coordinates"])
    out = []
    for f in lire("constellations.json"):
        ra, dec = f["geometry"]["coordinates"]
        p = f["properties"]
        out.append([f["id"], p["fr"], int(p["rank"]), ra % 360, dec, lignes.pop(f["id"], [])])
    return out


def messier():
    code = (ICI.parent / "astrotarget.py").read_text(encoding="utf-8")
    liste = re.search(r"^CATALOGUE = pd\.DataFrame\((\[.*?^\]), columns", code, re.S | re.M).group(1)
    return [[n, t, ra, dec, m, MESSIER_FR.get(n, "")] for n, t, ra, dec, m in ast.literal_eval(liste)]


def voie_lactee(l=1024, h=512):
    """Carte équirectangulaire (AD, déc) de la luminosité de la Voie lactée.

    Les contours font le tour du ciel : on les remplit en projection
    stéréographique galactique, où ce sont des courbes fermées simples.
    """
    g = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                  [0.4941094279, -0.4448296300, 0.7469822445],
                  [-0.8676661490, -0.1980763734, 0.4559837762]])

    def proj(ra, dec):
        ra, dec = np.radians(ra), np.radians(dec)
        v = g @ np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]).reshape(3, -1)
        return v[0] / (1 + v[2]), v[1] / (1 + v[2])

    n, ech = 4096, 4096 / 9.0
    total = np.zeros((n, n), np.float32)
    for f in lire("mw.json"):
        masque = Image.new("1", (n, n))
        for poly in f["geometry"]["coordinates"]:
            for anneau in poly:
                a = np.array(anneau)
                x, y = proj(a[:, 0], a[:, 1])
                im = Image.new("1", (n, n))
                ImageDraw.Draw(im).polygon(list(zip(n / 2 + x * ech, n / 2 + y * ech)), fill=1)
                masque = ImageChops.logical_xor(masque, im)
        total += np.asarray(masque, np.float32)
    ra, dec = np.meshgrid((np.arange(l) + .5) * 360 / l, 90 - (np.arange(h) + .5) * 180 / h)
    x, y = proj(ra.ravel(), dec.ravel())
    carte = map_coordinates(total, [n / 2 + y * ech, n / 2 + x * ech], order=1, mode="constant").reshape(h, l)
    m = ("nearest", "wrap")
    carte = 0.6 * gaussian_filter(carte, 3, mode=m) + 0.4 * gaussian_filter(carte, 11, mode=m)
    tampon = io.BytesIO()
    Image.fromarray((carte / carte.max() * 255).astype(np.uint8)).save(tampon, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(tampon.getvalue()).decode()


def declinaison():
    """Déclinaison magnétique (degrés, est positif), pas de 10°, lat -80→80, lon -180→180."""
    gm = GeoMag()
    return [[round(gm.calculate(glat=la, glon=lo, alt=0, time=2027.0).d, 1)
             for lo in range(-180, 181, 10)] for la in range(-80, 81, 10)]


donnees = {"etoiles": etoiles(), "constellations": constellations(), "messier": messier(),
           "declinaison": declinaison(), "voieLactee": voie_lactee()}
(ICI / "data.js").write_text(
    "// Fichier généré par build_data.py — ne pas modifier à la main.\n"
    "// Étoiles, constellations et Voie lactée : d3-celestial, (c) 2015 Olaf Frohn, licence BSD-3.\n"
    "const DONNEES={\n" + ",\n".join(
        f"{k}:{json.dumps(v, ensure_ascii=False, separators=(',', ':'))}" for k, v in donnees.items()) + "};\n",
    encoding="utf-8")
print({k: len(v) for k, v in donnees.items()}, (ICI / "data.js").stat().st_size)
