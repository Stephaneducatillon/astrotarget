"""Mécanique céleste : modèle képlérien, Soleil, Lune, hauteurs et passages.

Angles en degrés, distances en ua, dates en jours juliens UT (sauf mention TT).
Toutes les fonctions acceptent des tableaux numpy.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np

K_GAUSS = 0.01720209895          # constante de Gauss (ua^1.5 / jour)
C_UA_JOUR = 173.1446326847       # vitesse de la lumière
J2000 = 2451545.0
OBLIQUITE_J2000 = 23.43929111
DELTA_T = 69.2 / 86400.0         # TT - UT, valable pour les années 2020-2030
PAS_GRILLE = 289                 # 24 h par pas de 5 min

NIVEAUX_COMETE = tuple(range(0, 90, 10))
NIVEAUX_SOLEIL = (-0.833, -6.0, -12.0, -18.0)
HORIZON_LUNE = -0.833            # hauteur du centre : réfraction + demi-diamètre


def sind(x): return np.sin(np.radians(x))
def cosd(x): return np.cos(np.radians(x))


# ─── Dates ───────────────────────────────────────────────────────────────────
def jd_de_date(d: date) -> float:
    """JD à 0 h UT."""
    return d.toordinal() + 1721424.5


def datetime_de_jd(jd: float) -> datetime:
    return (datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
            + timedelta(days=float(jd) - J2000))


# ─── Éléments orbitaux ───────────────────────────────────────────────────────
@dataclass
class Elements:
    """Éléments osculateurs héliocentriques, écliptique J2000 (convention JPL)."""
    nom: str
    q: float            # distance au périhélie (ua)
    e: float
    i: float
    noeud: float        # longitude du nœud ascendant
    peri: float         # argument du périhélie
    tp: float           # date du périhélie (JD TDB)
    epoque: float       # époque d'osculation (JD TDB)
    m1: float | None = None   # magnitude totale absolue
    k1: float | None = None   # pente : m = M1 + 5 log Δ + K1 log r
    source: str = "JPL"

    @property
    def periode_jours(self) -> float | None:
        if self.e >= 1:
            return None
        return float(2 * np.pi / K_GAUSS * (self.q / (1 - self.e)) ** 1.5)

    def tp_proche(self, jd: float) -> float:
        """Passage au périhélie le plus proche de jd (modèle képlérien)."""
        p = self.periode_jours
        return self.tp if p is None else self.tp + p * round((jd - self.tp) / p)


# ─── Équation de Kepler ──────────────────────────────────────────────────────
def _stumpff(z):
    """Fonctions c2(z), c3(z) valables pour ellipse, parabole et hyperbole."""
    z = np.asarray(z, float)
    petit = np.abs(z) < 0.01
    s = np.sqrt(np.where(petit, 1.0, np.abs(z)))
    with np.errstate(over="ignore", invalid="ignore"):
        c2 = np.where(z > 0, (1 - np.cos(s)) / s**2, (np.cosh(s) - 1) / s**2)
        c3 = np.where(z > 0, (s - np.sin(s)) / s**3, (np.sinh(s) - s) / s**3)
    c2 = np.where(petit, 1/2 - z/24 + z**2/720 - z**3/40320, c2)
    c3 = np.where(petit, 1/6 - z/120 + z**2/5040 - z**3/362880, c3)
    return c2, c3


def position_orbitale(q, e, dt):
    """Position (x, y) dans le plan orbital, dt jours après le périhélie.

    Formulation en variable universelle : une seule équation pour toute
    excentricité, sans perte de précision au voisinage de e = 1.
        k·dt = q·s + e·s³·c3(αs²),  α = (1-e)/q
    """
    q, e, dt = np.broadcast_arrays(*(np.asarray(v, float) for v in (q, e, dt)))
    alpha = (1 - e) / q
    with np.errstate(divide="ignore", invalid="ignore"):
        periode = np.where(alpha > 0, 2*np.pi / (K_GAUSS * np.abs(alpha)**1.5), np.inf)
        dt = np.where(np.isfinite(periode), dt - periode * np.round(dt / periode), dt)
    signe, m = np.sign(dt), K_GAUSS * np.abs(dt)

    bas, haut = np.zeros_like(m), m / q          # la racine est encadrée
    s = np.minimum(haut, np.cbrt(6 * m / np.maximum(e, 0.1)))
    for _ in range(100):                         # Newton protégé par dichotomie
        c2, c3 = _stumpff(alpha * s**2)
        with np.errstate(over="ignore", invalid="ignore"):
            f = q*s + e * s**3 * c3 - m
            trop = ~(f <= 0)                     # inf / nan comptent comme trop grand
            haut, bas = np.where(trop, s, haut), np.where(trop, bas, s)
            suivant = s - f / (q + e * s**2 * c2)
        valide = (suivant >= bas) & (suivant <= haut)
        suivant = np.where(valide, suivant, (bas + haut) / 2)
        fini = np.all(np.abs(suivant - s) <= 1e-13 * (1 + s))
        s = suivant
        if fini:
            break
    c2, c3 = _stumpff(alpha * s**2)
    x = q - s**2 * c2
    y = signe * np.sqrt((1 + e) / q) * (q*s + (e - 1) * s**3 * c3)
    return x, y


def position_heliocentrique(el, jd_tt):
    """Vecteur héliocentrique équatorial J2000 (…, 3).

    `el` : Elements, ou tout objet dont les attributs sont des tableaux.
    """
    x, y = position_orbitale(el.q, el.e, np.asarray(jd_tt) - el.tp)
    co, so = cosd(el.noeud), sind(el.noeud)
    cw, sw = cosd(el.peri), sind(el.peri)
    ci, si = cosd(el.i), sind(el.i)
    X = (co*cw - so*sw*ci) * x + (-co*sw - so*cw*ci) * y
    Y = (so*cw + co*sw*ci) * x + (-so*sw + co*cw*ci) * y
    Z = (sw*si) * x + (cw*si) * y
    ce, se = cosd(OBLIQUITE_J2000), sind(OBLIQUITE_J2000)
    return np.stack([X, ce*Y - se*Z, se*Y + ce*Z], axis=-1)


# ─── Repères ─────────────────────────────────────────────────────────────────
def _precession(jd_tt):
    """Matrices J2000 → équateur moyen de la date (UAI 1976)."""
    t = (np.asarray(jd_tt, float) - J2000) / 36525
    zeta = (2306.2181*t + 0.30188*t**2 + 0.017998*t**3) / 3600
    z = (2306.2181*t + 1.09468*t**2 + 0.018203*t**3) / 3600
    th = (2004.3109*t - 0.42665*t**2 - 0.041833*t**3) / 3600
    cz, sz, cZ, sZ, ct, st = cosd(z), sind(z), cosd(zeta), sind(zeta), cosd(th), sind(th)
    return np.stack([
        np.stack([cz*ct*cZ - sz*sZ, -cz*ct*sZ - sz*cZ, -cz*st], -1),
        np.stack([sz*ct*cZ + cz*sZ, -sz*ct*sZ + cz*cZ, -sz*st], -1),
        np.stack([st*cZ, -st*sZ, ct], -1)], -2)


def _vers_ad_dec(v):
    ad = np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360
    dec = np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))
    return ad, dec


def _obliquite(jd_tt):
    return 23.4392911 - 0.0130042 * (np.asarray(jd_tt, float) - J2000) / 36525


def _ecliptique_vers_equateur(lon, lat, jd_tt):
    eps = _obliquite(jd_tt)
    x, y, z = cosd(lat)*cosd(lon), cosd(lat)*sind(lon), sind(lat)
    return np.stack([x, cosd(eps)*y - sind(eps)*z, sind(eps)*y + cosd(eps)*z], -1)


# ─── Soleil et Lune ──────────────────────────────────────────────────────────
def soleil(jd_tt):
    """Vecteur géocentrique du Soleil, équateur moyen de la date (Meeus ch. 25)."""
    t = (np.asarray(jd_tt, float) - J2000) / 36525
    L = 280.46646 + 36000.76983*t + 0.0003032*t**2
    M = 357.52911 + 35999.05029*t - 0.0001537*t**2
    e = 0.016708634 - 0.000042037*t
    c = ((1.914602 - 0.004817*t)*sind(M) + (0.019993 - 0.000101*t)*sind(2*M)
         + 0.000289*sind(3*M))
    r = 1.000001018 * (1 - e**2) / (1 + e*cosd(M + c))
    return r[..., None] * _ecliptique_vers_equateur(L + c, 0.0*t, jd_tt)


# Termes principaux de Meeus ch. 47 : D, M, M', F, coefficient (1e-6 degré ; km)
_LUNE_L = np.array([
    (0,0,1,0,6288774), (2,0,-1,0,1274027), (2,0,0,0,658314), (0,0,2,0,213618),
    (0,1,0,0,-185116), (0,0,0,2,-114332), (2,0,-2,0,58793), (2,-1,-1,0,57066),
    (2,0,1,0,53322), (2,-1,0,0,45758), (0,1,-1,0,-40923), (1,0,0,0,-34720),
    (0,1,1,0,-30383), (2,0,0,-2,15327), (0,0,1,2,-12528), (0,0,1,-2,10980),
    (4,0,-1,0,10675), (0,0,3,0,10034), (4,0,-2,0,8548), (2,1,-1,0,-7888),
    (2,1,0,0,-6766), (1,0,-1,0,-5163), (1,1,0,0,4987), (2,-1,1,0,4036)], float)
_LUNE_B = np.array([
    (0,0,0,1,5128122), (0,0,1,1,280602), (0,0,1,-1,277693), (2,0,0,-1,173237),
    (2,0,-1,1,55413), (2,0,-1,-1,46271), (2,0,0,1,32573), (0,0,2,1,17198),
    (2,0,1,-1,9266), (0,0,2,-1,8822), (2,-1,0,-1,8216), (2,0,-2,-1,4324),
    (2,0,1,1,4200)], float)
_LUNE_R = np.array([
    (0,0,1,0,-20905.355), (2,0,-1,0,-3699.111), (2,0,0,0,-2955.968),
    (0,0,2,0,-569.925), (0,1,0,0,48.888), (2,0,-2,0,246.158),
    (2,-1,-1,0,-152.138), (2,0,1,0,-170.733), (2,-1,0,0,-204.586),
    (0,1,-1,0,-129.620), (1,0,0,0,108.743), (0,1,1,0,104.755)], float)


def lune(jd_tt):
    """AD, déclinaison (équateur de la date), distance (km), fraction éclairée."""
    jd_tt = np.asarray(jd_tt, float)
    t = (jd_tt - J2000) / 36525
    Lp = 218.3164477 + 481267.88123421*t - 0.0015786*t**2
    args = np.stack([297.8501921 + 445267.1114034*t - 0.0018819*t**2,
                     357.5291092 + 35999.0502909*t,
                     134.9633964 + 477198.8675055*t + 0.0087414*t**2,
                     93.2720950 + 483202.0175233*t - 0.0036539*t**2], -1)
    somme = lambda tab, f: f(args @ tab[:, :4].T) @ tab[:, 4]
    lon = Lp + somme(_LUNE_L, sind) / 1e6
    lat = somme(_LUNE_B, sind) / 1e6
    dist = 385000.56 + somme(_LUNE_R, cosd)
    v = _ecliptique_vers_equateur(lon, lat, jd_tt)
    s = soleil(jd_tt)
    cos_elong = np.sum(v * s, -1) / np.linalg.norm(s, axis=-1)
    ad, dec = _vers_ad_dec(v)
    return ad, dec, dist, (1 - cos_elong) / 2


# ─── Comète ──────────────────────────────────────────────────────────────────
def comete(el, jd_ut):
    """AD/Déc J2000 et de la date, r, Δ, élongation, magnitude (tableaux)."""
    jd_tt = np.asarray(jd_ut, float) + DELTA_T
    P = _precession(jd_tt)
    sol = np.einsum("...ji,...j->...i", P, soleil(jd_tt))      # date → J2000
    tau = 0.0
    for _ in range(3):                                         # temps de lumière
        helio = position_heliocentrique(el, jd_tt - tau)
        geo = helio + sol
        delta = np.linalg.norm(geo, axis=-1)
        tau = delta / C_UA_JOUR
    r = np.linalg.norm(helio, axis=-1)
    ad0, dec0 = _vers_ad_dec(geo)
    ad, dec = _vers_ad_dec(np.einsum("...ij,...j->...i", P, geo))
    cos_el = np.sum(geo * sol, -1) / (delta * np.linalg.norm(sol, axis=-1))
    return dict(ad2000=ad0, dec2000=dec0, ad=ad, dec=dec, r=r, delta=delta,
                elongation=np.degrees(np.arccos(np.clip(cos_el, -1, 1))),
                mag=magnitude(el.m1, el.k1, r, delta))


def magnitude(m1, k1, r, delta):
    """Magnitude totale ; NaN si le JPL ne publie pas de M1."""
    if m1 is None:
        return np.full_like(np.asarray(r, float), np.nan)
    return m1 + 5*np.log10(delta) + (10.0 if k1 is None else k1)*np.log10(r)


# ─── Coordonnées locales ─────────────────────────────────────────────────────
@dataclass
class Site:
    nom: str
    lat: float
    lon: float          # positive vers l'est
    detail: str = ""


def angle_horaire(ad, jd_ut, lon):
    jd_ut = np.asarray(jd_ut, float)
    t = (jd_ut - J2000) / 36525
    tsmg = 280.46061837 + 360.98564736629*(jd_ut - J2000) + 0.000387933*t**2
    return (tsmg + lon - ad + 180) % 360 - 180


def hauteur_azimut(ad, dec, jd_ut, site):
    """Hauteur géométrique et azimut (0° = nord, 90° = est)."""
    h = angle_horaire(ad, jd_ut, site.lon)
    x = -sind(site.lat)*cosd(h)*cosd(dec) + cosd(site.lat)*sind(dec)
    y = -sind(h)*cosd(dec)
    z = np.clip(sind(site.lat)*sind(dec) + cosd(site.lat)*cosd(dec)*cosd(h), -1, 1)
    return np.degrees(np.arcsin(z)), np.degrees(np.arctan2(y, x)) % 360


def hauteur_comete(el, jd_ut, site):
    c = comete(el, jd_ut)
    return hauteur_azimut(c["ad"], c["dec"], jd_ut, site)[0]


def hauteur_soleil(jd_ut, site):
    ad, dec = _vers_ad_dec(soleil(np.asarray(jd_ut, float) + DELTA_T))
    return hauteur_azimut(ad, dec, jd_ut, site)[0]


def hauteur_lune(jd_ut, site):
    """Hauteur topocentrique (parallaxe comprise)."""
    ad, dec, dist, _ = lune(np.asarray(jd_ut, float) + DELTA_T)
    h = hauteur_azimut(ad, dec, jd_ut, site)[0]
    return h - np.degrees(np.arcsin(6378.14 / dist * cosd(h)))


# ─── Instants de passage ─────────────────────────────────────────────────────
def _racines(f, grille_jd, valeurs):
    """Racines de f encadrées par la grille : (lignes, instants JD, montant)."""
    a, b = valeurs[:, :-1], valeurs[:, 1:]
    lig, col = np.nonzero((a < 0) != (b < 0))
    t0, t1 = grille_jd[lig, col], grille_jd[lig, col + 1]
    montant = a[lig, col] < 0
    for _ in range(14):                          # 5 min / 2^14 ≈ 0,02 s
        tm = (t0 + t1) / 2
        avant = (f(tm) < 0) == montant
        t0, t1 = np.where(avant, tm, t0), np.where(avant, t1, tm)
    return lig, (t0 + t1) / 2, montant


@dataclass
class Resultat:
    """Tout ce qu'il faut pour tracer et tabuler un diagramme."""
    el: Elements
    site: Site
    dates: list            # date du soir de chaque nuit (une ligne par nuit)
    heure_centre: int      # heure TU au centre du graphique (minuit local moyen)
    grille_jd: np.ndarray  # (nuits, PAS_GRILLE)
    h_comete: np.ndarray
    h_soleil: np.ndarray
    h_lune: np.ndarray
    centre: dict           # éphéméride au milieu de chaque nuit
    lune_eclairee: np.ndarray
    passages: list         # dictionnaires triés par instant

    def heure(self, lig, jd):
        """Abscisse 0-24 h depuis le bord gauche."""
        return (np.asarray(jd) - self.grille_jd[lig, 0]) * 24


def calculer(el: Elements, site: Site, debut: date, fin: date) -> Resultat:
    n = (fin - debut).days + 1
    if n < 2:
        raise ValueError("La date de fin doit être postérieure à la date de début.")
    if n > 800:
        raise ValueError("Période trop longue : 800 nuits au maximum.")
    dates = [debut + timedelta(days=k) for k in range(n)]
    # Chaque ligne va de midi à midi en temps local moyen, arrondi à l'heure TU.
    decalage = round(-site.lon / 15)
    depart = np.array([jd_de_date(d) for d in dates]) + 0.5 + decalage/24
    grille = depart[:, None] + np.linspace(0, 1, PAS_GRILLE)[None, :]

    eph = comete(el, grille)
    hc = hauteur_azimut(eph["ad"], eph["dec"], grille, site)[0]
    hs, hl = hauteur_soleil(grille, site), hauteur_lune(grille, site)

    passages = []

    def ajouter(astre, evenement, niveau, lig, t):
        passages.extend(dict(nuit=int(l), jd=float(x), astre=astre,
                             evenement=ev, niveau=niveau)
                        for l, x, ev in zip(lig, t, evenement))

    def niveaux(astre, f, valeurs, liste):
        for niv in liste:
            lig, t, montant = _racines(lambda x: f(x) - niv, grille, valeurs - niv)
            ajouter(astre, np.where(montant, "montée", "descente"), niv, lig, t)

    niveaux("comète", lambda x: hauteur_comete(el, x, site), hc, NIVEAUX_COMETE)
    niveaux("Soleil", lambda x: hauteur_soleil(x, site), hs, NIVEAUX_SOLEIL)
    niveaux("Lune", lambda x: hauteur_lune(x, site), hl, (HORIZON_LUNE,))

    # Méridien supérieur : sin H s'annule en croissant.
    sin_h = lambda x: sind(angle_horaire(comete(el, x)["ad"], x, site.lon))
    lig, t, montant = _racines(sin_h, grille, sind(angle_horaire(eph["ad"], grille, site.lon)))
    ajouter("comète", ["méridien"] * int(montant.sum()), None, lig[montant], t[montant])

    if passages:                                 # état du ciel à chaque instant
        passages.sort(key=lambda p: p["jd"])
        t = np.array([p["jd"] for p in passages])
        c = comete(el, t)
        alt, az = hauteur_azimut(c["ad"], c["dec"], t, site)
        sol, lun = hauteur_soleil(t, site), hauteur_lune(t, site)
        for k, p in enumerate(passages):
            p.update(ad=float(c["ad2000"][k]), dec=float(c["dec2000"][k]),
                     hauteur=float(alt[k]), azimut=float(az[k]), mag=float(c["mag"][k]),
                     h_soleil=float(sol[k]), h_lune=float(lun[k]))

    milieu = grille[:, PAS_GRILLE // 2]
    return Resultat(el, site, dates, decalage % 24, grille, hc, hs, hl,
                    comete(el, milieu), lune(milieu + DELTA_T)[3], passages)


# ─── Mise en forme ───────────────────────────────────────────────────────────
def format_ad(ad):
    s = round(float(ad) / 15 * 36000) % 864000
    return f"{s//36000:02d}h{s//600%60:02d}m{s%600/10:04.1f}s"


def format_dec(dec):
    s = round(abs(float(dec)) * 3600)
    return f"{'-' if dec < 0 else '+'}{s//3600:02d}°{s//60%60:02d}'{s%60:02d}\""
