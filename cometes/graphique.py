"""Composition automatique du diagramme d'observabilité (Figure matplotlib)."""
from __future__ import annotations

import math

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

from .calcul import Resultat, datetime_de_jd, format_ad, format_dec, hauteur_azimut

FOND = "#04060e"
CADRE = "#1d3a52"
TEXTE, TEXTE_2, OR = "#f1f5f9", "#94a3b8", "#fbbf24"
MONO = "DejaVu Sans Mono"
COULEUR_HAUTEUR = {0: "#f43f5e", 10: "#fb923c", 20: "#fcd34d", 30: "#a3e635", 40: "#34d399",
                   50: "#5eead4", 60: "#67e8f9", 70: "#38bdf8", 80: "#a5b4fc"}
COULEUR_SOLEIL = {-0.833: "#f59e0b", -6.0: "#0ea5e9", -12.0: "#818cf8", -18.0: "#c084fc"}
NOM_SOLEIL = {-0.833: "Lever & coucher du Soleil", -6.0: "Crépuscule civil (-6°)",
              -12.0: "Crépuscule nautique (-12°)", -18.0: "Crépuscule astro. (-18°)"}
MERIDIEN = "#f07cf5"
LUNE = "#fde047"
# Fond de ciel selon la hauteur du Soleil : nuit noire → plein jour.
CIEL_H = [-18, -12, -6, -0.833, 6]
CIEL_RVB = np.array([(4, 6, 14), (9, 16, 38), (18, 33, 74), (44, 70, 130), (61, 90, 152)]) / 255
VOILE_LUNE = np.array([214, 190, 62]) / 255

LARGEUR, HAUTEUR = 12.0, 9.4                      # pouces
GAUCHE, DROITE, HAUT, BAS = 0.086, 0.920, 0.832, 0.235


@rc_context({"font.family": "DejaVu Sans"})     # livrée avec matplotlib : même rendu partout
def tracer(res: Resultat, observatoire: str = "", logo: str = "") -> Figure:
    fig = Figure(figsize=(LARGEUR, HAUTEUR), dpi=100, facecolor=FOND)
    fig.add_artist(Rectangle((0.011, 0.013), 0.978, 0.974, transform=fig.transFigure,
                             fill=False, ec=CADRE, lw=1.4))
    ax = fig.add_axes((GAUCHE, BAS, DROITE - GAUCHE, HAUT - BAS), facecolor=FOND)
    n = len(res.dates)
    ax.set_xlim(0, 24)
    ax.set_ylim(n - 0.5, -0.5)

    _ciel(ax, res)
    _courbes(ax, res)
    _axes(ax, res)
    occupe = _Etiquettes(ax)
    bornes = _magnitude(ax, res, occupe)
    _etiquettes_hauteur(ax, res, occupe)
    _entete(fig, res, observatoire, logo)
    _legende(fig, res, bornes is not None)
    fig.resultat, fig.trace = res, ax             # lus par l'interface (survol)
    return fig


def _ciel(ax, res):
    rvb = np.stack([np.interp(res.h_soleil, CIEL_H, CIEL_RVB[:, k]) for k in range(3)], -1)
    voile = (0.62 * res.lune_eclairee[:, None] * (res.h_lune > -0.833))[..., None]
    rvb = rvb * (1 - voile) + VOILE_LUNE * voile
    n = len(res.dates)
    demi = 12 / (rvb.shape[1] - 1)
    ax.imshow(rvb, extent=(-demi, 24 + demi, n - 0.5, -0.5), aspect="auto",
              interpolation="nearest", zorder=0)
    ax.set_xlim(0, 24)


def _courbes(ax, res):
    x, y = np.linspace(0, 24, res.h_comete.shape[1]), np.arange(len(res.dates))
    hs = list(COULEUR_SOLEIL)[::-1]
    # On écarte les niveaux jamais franchis, pour lesquels contour émet un avertissement.
    for z, niveaux, couleurs, lw, zo in (
            (res.h_soleil, hs, COULEUR_SOLEIL, 1.2, 3),
            (res.h_comete, list(COULEUR_HAUTEUR), COULEUR_HAUTEUR, 1.5, 4)):
        niv = [v for v in niveaux if z.min() < v < z.max()]
        if niv:
            ax.contour(x, y, z, levels=niv, colors=[couleurs[v] for v in niv],
                       linewidths=lw, linestyles="solid", zorder=zo)

    # Points calculés d'iso-hauteur, un par nuit et par passage.
    for niv, coul in COULEUR_HAUTEUR.items():
        pts = [(res.heure(p["nuit"], p["jd"]), p["nuit"]) for p in res.passages
               if p["astre"] == "comète" and p["niveau"] == niv]
        if pts:
            ax.plot(*zip(*pts), ls="none", marker="o", ms=2.1, mew=0, color=coul, zorder=4)

    lune = [(res.heure(p["nuit"], p["jd"]), p["nuit"]) for p in res.passages
            if p["astre"] == "Lune"]
    if lune:
        lx, ly = np.array(lune).T
        ax.vlines(lx, ly - 0.5, ly + 0.5, color=LUNE, lw=1.8, zorder=3)

    mer = [(res.heure(p["nuit"], p["jd"]), p["nuit"]) for p in res.passages
           if p["evenement"] == "méridien"]
    # Un passage par nuit avance peu : une ligne se coupe quand elle sort du cadre.
    segments = []
    for px, py in mer:
        proche = [s for s in segments if 0 < py - s[-1][1] <= 2 and abs(px - s[-1][0]) < 2]
        if proche:
            proche[0].append((px, py))
        else:
            segments.append([(px, py)])
    for s in segments:
        ax.plot(*zip(*s), color=MERIDIEN, lw=1.7, zorder=4)


def _axes(ax, res):
    n = len(res.dates)
    for s in ax.spines.values():
        s.set_visible(False)
    heures = np.arange(0, 25, 2)
    noms = [f"{(res.heure_centre + 12 + h) % 24:02d}h" for h in heures]
    ax.set_xticks(heures, noms)
    ax.tick_params(axis="x", top=True, labeltop=True, length=0, pad=5)
    ax.tick_params(axis="y", length=0, pad=6)
    pas = next(p for p in (1, 2, 3, 4, 5, 7, 8, 10, 14, 15, 20, 30, 45, 60) if n / p <= 17)
    lignes = np.arange(0, n, pas)
    ax.set_yticks(lignes, [res.dates[k].strftime("%m-%d") for k in lignes])
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set(family=MONO, fontsize=7.6, color=TEXTE_2)
    for k in (6, len(heures) + 6):                # minuit local, en haut et en bas
        t = (ax.xaxis.get_ticklabels() + [m.label2 for m in ax.xaxis.get_major_ticks()])[k]
        t.set(color="#38bdf8", fontweight="bold")
    ax.grid(color="white", alpha=0.07, lw=0.6, zorder=2)
    ax.axvline(12, color="#38bdf8", alpha=0.6, lw=1, zorder=2)
    for k in lignes:
        f = 100 * res.lune_eclairee[k]
        ax.text(24.2, k, f"☾ {f:.0f}%", family="DejaVu Sans", fontsize=7.6, va="center",
                color=LUNE if f >= 70 else TEXTE_2, fontweight="bold" if f >= 70 else "normal")


class _Etiquettes:
    """Pose des pastilles sans chevauchement."""

    def __init__(self, ax):
        self.ax, self.boites = ax, []

    def poser(self, x, y, texte, couleur, decalages=((0, 0),), z=6, force=False):
        w, h = 5.0 * len(texte) + 9, 14           # taille de la pastille en pixels
        px, py = self.ax.transData.transform((x, y))
        cadre = self.ax.bbox
        for dx, dy in decalages:
            cx, cy = px + dx, py + dy
            b = (cx - w/2, cy - h/2, cx + w/2, cy + h/2)
            dehors = b[0] < cadre.x0 or b[2] > cadre.x1 + 2
            if dehors or any(b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3]
                             for o in self.boites):
                continue
            self.boites.append(b)
            X, Y = self.ax.transData.inverted().transform((cx, cy))
            self.ax.text(X, Y, texte, color=couleur, fontsize=6.8, family=MONO,
                         fontweight="bold", ha="center", va="center", zorder=z,
                         bbox=dict(boxstyle="round,pad=0.28", fc="#0b1120", ec=couleur, lw=0.9))
            return True
        return False


def _magnitude(ax, res, occupe):
    mag = res.centre["mag"]
    if not np.all(np.isfinite(mag)):
        return None
    bas, haut = math.floor(mag.min()), math.ceil(mag.max())
    if haut == bas:
        haut += 1
    x, y = 24 * (mag - bas) / (haut - bas), np.arange(len(mag))
    ax.plot(x, y, color=OR, lw=2.1, zorder=5)
    n = len(mag)
    for k in np.unique(np.linspace(0, n - 1, min(7, n)).round().astype(int)):
        ax.plot(x[k], y[k], "o", ms=5, color=OR, zorder=6, clip_on=False)
        occupe.poser(x[k], y[k], f"m{mag[k]:.1f}", "#fde68a",
                     ((25, 0), (-25, 0), (25, 12), (-25, 12), (25, -12), (-25, -12)), z=8)
    for pos, val, ha in ((0, f"Mag. à {res.heure_centre:02d}h TU : {bas}", "left"),
                         (1, f"{haut}", "right")):
        ax.text(pos, 1.043, val, transform=ax.transAxes, color=OR, fontsize=7,
                family=MONO, fontweight="bold", ha=ha, va="bottom")
    return bas, haut


def _etiquettes_hauteur(ax, res, occupe):
    n = len(res.dates)
    par_nuit = {}
    for p in res.passages:
        if p["astre"] == "comète" and p["niveau"] is not None:
            par_nuit.setdefault(p["nuit"], []).append(p)
    rangs = [n * f for f in (0.03, 0.18, 0.34, 0.50, 0.66, 0.82, 0.97)]
    for k in sorted({min(n - 1, int(r)) for r in rangs}):
        for p in par_nuit.get(k, []):
            occupe.poser(res.heure(k, p["jd"]), k, f"{p['niveau']}°",
                         COULEUR_HAUTEUR[p["niveau"]], ((0, 0), (0, 15), (0, -15)))


def _texte_ajuste(fig, x, y, texte, largeur, mini, **style):
    """Écrit le texte en réduisant sa taille jusqu'à `mini`, puis en l'abrégeant."""
    t = fig.text(x, y, texte, va="center", **style)
    trop = lambda: t.get_window_extent().width > largeur * fig.bbox.width
    while trop() and t.get_fontsize() > mini:
        t.set_fontsize(t.get_fontsize() - 0.5)
    while trop() and len(texte) > 1:
        texte = texte[:-1].rstrip(" ,")
        t.set_text(texte + "…")


def _entete(fig, res, observatoire, logo):
    s = res.site
    _texte_ajuste(fig, 0.024, 0.957, f"{res.el.nom} — Diagramme d'observabilité", 0.68, 11,
                  color=TEXTE, fontsize=17, fontweight="bold")
    fig.text(0.024, 0.922, f"Site : {s.lat:.2f}°, {s.lon:.2f}° | Période : {res.dates[0]} → "
             f"{res.dates[-1]} | Heures TU", color=TEXTE_2, fontsize=9.6, family=MONO, va="center")

    x0, x1, y0, y1 = 0.722, 0.978, 0.906, 0.974   # cartouche du site
    fig.add_artist(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, transform=fig.transFigure,
                                  boxstyle="round,pad=0,rounding_size=0.007",
                                  fc="#0d1428", ec="#334155", lw=1))
    x = x0 + 0.012
    image = _lire_logo(logo)
    if image is not None:
        a = fig.add_axes((x0 + 0.006, y0 + 0.006, 0.048, y1 - y0 - 0.012))
        a.imshow(image)
        a.axis("off")
        x = x0 + 0.060
    detail = s.detail
    if detail.count(",") > 2:                     # « canton, département, région, …, pays »
        detail = ", ".join(detail.split(", ")[1:3])
    titre, detail = (observatoire, s.nom) if observatoire else (s.nom, detail)
    place = x1 - x - 0.008
    _texte_ajuste(fig, x, 0.951 if detail else 0.940, titre, place, 6.5, color=TEXTE,
                  fontsize=9.2, fontweight="bold")
    _texte_ajuste(fig, x, 0.927, detail, place, 6.5, color=TEXTE_2, fontsize=7.8, family=MONO)


def _lire_logo(chemin):
    if not chemin:
        return None
    try:
        from PIL import Image
        with Image.open(chemin) as im:
            im = im.convert("RGBA")
            im.thumbnail((400, 400))
            return np.asarray(im)
    except (OSError, ValueError):
        return None                               # logo déplacé ou illisible


def _legende(fig, res, avec_mag):
    def titre(x, t):
        fig.text(x, 0.187, t, color="#cbd5e1", fontsize=9, fontweight="bold", va="center")

    def entree(x, rang, texte, couleur, **style):
        y = 0.162 - 0.0215 * rang
        fig.add_artist(Line2D([x, x + 0.015], [y, y], color=couleur, lw=2.2,
                              transform=fig.transFigure, **style))
        fig.text(x + 0.022, y, texte, color="#e2e8f0", fontsize=8.4, va="center")

    titre(0.024, "SOLEIL & CRÉPUSCULES")
    for k, (niv, coul) in enumerate(COULEUR_SOLEIL.items()):
        entree(0.024, k, NOM_SOLEIL[niv], coul)

    titre(0.300, "LUNE")
    entree(0.300, 0, "Lever & coucher de la Lune", LUNE, linestyle=(0, (1.2, 0.8)))
    y = 0.162 - 0.0215
    fig.add_artist(Rectangle((0.300, y - 0.007), 0.015, 0.014, transform=fig.transFigure,
                             fc="#59501f", ec="#a3913a", lw=0.8))
    fig.text(0.322, y, "Lune présente (opacité ∝ phase)", color="#e2e8f0", fontsize=8.4, va="center")
    fig.text(0.300, y - 0.0215, "☾ % : fraction éclairée au milieu de la nuit",
             color=TEXTE_2, fontsize=8.4, va="center")

    titre(0.590, "HAUTEUR DE LA COMÈTE (PAS DE 10°)")
    for niv, coul in COULEUR_HAUTEUR.items():
        k = niv // 10
        entree(0.590 + 0.105 * (k // 5), k % 5, "0° (horizon)" if k == 0 else f"{niv}°", coul)
    entree(0.800, 0, "Passage au méridien", MERIDIEN)
    if avec_mag:
        entree(0.800, 1, "Évolution de la magnitude", OR)

    el = res.el
    tp = el.tp_proche(float(np.mean(res.grille_jd)))
    fig.text(0.024, 0.030,
             f"Éléments {el.source}, époque {datetime_de_jd(el.epoque):%Y-%m-%d} : "
             f"q {el.q:.4f} ua, e {el.e:.5f}, i {el.i:.2f}°, "
             f"périhélie {datetime_de_jd(tp):%Y-%m-%d}. "
             "Modèle képlérien. Chaque ligne est la nuit qui commence le soir indiqué.",
             color="#7c8aa0", fontsize=7.2, va="center")


def lecture(res: Resultat, x: float, y: float) -> str:
    """Texte de survol : état de la comète au point (heure, nuit) du graphique."""
    from .calcul import comete, hauteur_lune, hauteur_soleil
    k = int(np.clip(round(y), 0, len(res.dates) - 1))
    jd = np.array([res.grille_jd[k, 0] + np.clip(x, 0, 24) / 24])
    c = comete(res.el, jd)
    alt, az = hauteur_azimut(c["ad"], c["dec"], jd, res.site)
    mag = "" if np.isnan(c["mag"][0]) else f"   mag {c['mag'][0]:.1f}"
    return (f"{datetime_de_jd(jd[0]):%Y-%m-%d %H:%M} TU   hauteur {alt[0]:.1f}°   "
            f"azimut {az[0]:.0f}°   AD {format_ad(c['ad2000'][0])}   "
            f"Déc {format_dec(c['dec2000'][0])}{mag}   Soleil {hauteur_soleil(jd, res.site)[0]:.0f}°"
            f"   Lune {hauteur_lune(jd, res.site)[0]:.0f}°")
