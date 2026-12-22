"""Traitements d'image. Chaque fonction prend et rend une `Image`, sans modifier l'entrée.

Le registre PROCESSES décrit les paramètres : l'interface graphique, la ligne de
commande et les recettes JSON en sont générées.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import kernels as K, stars as S
from .io import Image, _copy_meta


class ProcessError(Exception):
    """Erreur destinée à être montrée telle quelle à l'utilisateur."""


@dataclass
class P:
    """Paramètre : nombre (min, max), booléen, ou choix parmi `choices`."""
    key: str
    label: str
    default: object
    lo: float = 0.0
    hi: float = 1.0
    decimals: int = 2
    choices: dict | None = None
    tip: str = ""


@dataclass
class Process:
    id: str
    label: str
    group: str
    fn: object
    params: list[P] = field(default_factory=list)
    tip: str = ""
    linear: bool | None = None        # True : avant l'étirement ; False : après


PROCESSES: dict[str, Process] = {}


def process(id, label, group, *params, tip="", linear=None):
    def deco(fn):
        PROCESSES[id] = Process(id, label, group, fn, list(params), tip, linear)
        return fn
    return deco


def apply(img: Image, id: str, **kw) -> Image:
    if id not in PROCESSES:
        raise ProcessError(f"Traitement inconnu : {id}")
    pr = PROCESSES[id]
    known = {p.key for p in pr.params}
    if set(kw) - known:
        raise ProcessError(f"{pr.label} : paramètre inconnu {', '.join(sorted(set(kw) - known))}")
    full = {p.key: kw.get(p.key, p.default) for p in pr.params}
    data = img.data.copy()                # les traitements travaillent en place
    if not np.isfinite(data).all():
        # Bords non couverts : comblés par la médiane pour ne pas contaminer les filtres
        data = np.stack([np.where(np.isfinite(c), c, np.nanmedian(c) if np.isfinite(c).any() else 0) for c in data]).astype(np.float32)
    out = pr.fn(Image(data, _copy_meta(img.meta)), **full)
    out.data = np.ascontiguousarray(out.data, np.float32)
    out.meta["history"] = [*img.meta.get("history", []), "@" + json.dumps({"id": id, **full})]
    return out


def recipe(img: Image) -> list[dict]:
    """Étapes appliquées à une image, rejouables avec `replay`."""
    return [json.loads(h[1:]) for h in img.meta.get("history", []) if h.startswith("@")]


def replay(img: Image, steps: list[dict], progress=None) -> Image:
    for i, st in enumerate(steps):
        st = dict(st)
        pid = st.pop("id", "")
        if progress:
            progress(i / len(steps), PROCESSES[pid].label if pid in PROCESSES else pid)
        img = apply(img, pid, **st)
    return img


# ── Outils ──

def _lum(d):
    return S.luminance(d)


def _rescale_lum(d, old, new):
    """Applique à la couleur le changement de luminance, sans dériver la teinte."""
    if d.shape[0] == 1:
        return new[None]
    eps = 1e-4
    return d * ((np.maximum(new, 0) + eps) / (np.maximum(old, 0) + eps))[None]


def _sigma(plane):
    """Fond et bruit robustes d'un plan."""
    st = max(1, int(np.sqrt(plane.size / 1e6)))
    v = plane[::st, ::st].ravel()
    med = np.median(v)
    for _ in range(4):
        sd = 1.4826 * np.median(np.abs(v - med))
        k = v[np.abs(v - med) < 3 * sd + 1e-12]
        if len(k) < 100 or len(k) == len(v):
            break
        v = k
        med = np.median(v)
    return float(med), float(1.4826 * np.median(np.abs(v - med)))


def _smoothstep(x, a, b):
    t = np.clip((x - a) / max(b - a, 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def starlet(plane, n):
    """Décomposition à trous : liste de n plans de détail + résidu lissé."""
    out, c = [], np.ascontiguousarray(plane, np.float32)
    for j in range(n):
        s = K.atrous(c, 2 ** j)
        out.append(c - s)
        c = s
    return out, c


# ── Fonctions de transfert ──

def mtf(x, m):
    return (m - 1) * x / ((2 * m - 1) * x - m)


def autostretch_params(data, target=0.2, shadows=-2.8, linked=True, floor=0.0):
    """[(noirs, demi-tons)] par canal, d'après le fond et le bruit du ciel (au moins `floor`)."""
    st = max(1, int(np.sqrt(data[0].size / 1e6)))
    res = []
    for c in data:
        v = c[::st, ::st]
        v = v[np.isfinite(v)]
        med = float(np.median(v)) if v.size else 0.0
        res.append((med, float(1.4826 * np.median(np.abs(v - med))) if v.size else 0.0))
    res = [(m, max(s, floor)) for m, s in res]
    if linked:
        res = [tuple(np.mean(res, 0))] * len(res)
    out = []
    for med, mad in res:
        c0 = min(max(med + shadows * mad, 0.0), 0.99) if med > 0 else med + shadows * mad
        x = (med - c0) / (1 - c0)
        out.append((c0, float(mtf(x, target)) if 0 < x < 1 else 0.5))
    return out


def apply_stf(data, params):
    out = np.empty_like(data)
    for i, (c0, m) in enumerate(params):
        out[i] = mtf(np.clip((data[i] - c0) / (1 - c0), 0, 1), m)
    return out


# ───────────────────────── Géométrie ─────────────────────────

@process("autocrop", "Recadrage automatique", "Géométrie", tip="Retire les bords non couverts par toutes les brutes.")
def _autocrop(img):
    b = img.meta.pop("autocrop", None)
    if b:
        img.data = img.data[:, b[1]:b[3], b[0]:b[2]]
    return img


@process("crop", "Recadrer", "Géométrie", P("x", "Gauche (%)", 0.0, 0, 95, 1), P("y", "Haut (%)", 0.0, 0, 95, 1),
         P("w", "Largeur (%)", 100.0, 1, 100, 1), P("h", "Hauteur (%)", 100.0, 1, 100, 1),
         tip="Maj + glisser dans l'image remplit ces valeurs.")
def _crop(img, x, y, w, h):
    _, H, W = img.shape
    x0, y0 = int(x / 100 * W), int(y / 100 * H)
    x1, y1 = min(W, max(x0 + 16, round((x + w) / 100 * W))), min(H, max(y0 + 16, round((y + h) / 100 * H)))
    img.meta.pop("autocrop", None)
    img.data = img.data[:, y0:y1, x0:x1]
    return img


@process("rotate", "Rotation / miroir", "Géométrie", P("op", "Opération", "90", choices={
    "90": "90° horaire", "180": "180°", "270": "90° antihoraire", "h": "Miroir horizontal", "v": "Miroir vertical"}))
def _rotate(img, op):
    img.meta.pop("autocrop", None)
    d = img.data
    img.data = d[:, :, ::-1] if op == "h" else d[:, ::-1] if op == "v" else np.rot90(d, {"90": -1, "180": 2, "270": 1}[op], (1, 2))
    return img


@process("bin", "Réduire (binning)", "Géométrie", P("n", "Facteur", 2, 2, 4, 0), tip="Moyenne n × n : gagne en rapport signal/bruit.")
def _bin(img, n):
    n = int(n)
    C, H, W = img.shape
    img.meta.pop("autocrop", None)
    img.data = img.data[:, :H // n * n, :W // n * n].reshape(C, H // n, n, W // n, n).mean((2, 4))
    if img.meta.get("pixel"):
        img.meta["pixel"] *= n
    return img


# ───────────────────── Données linéaires ─────────────────────

def background_model(data, model="rbf", grid=16, smooth=0.3, tolerance=2.0, degree=2):
    """Modèle de fond de ciel, ajusté sur les cellules sans objet."""
    from scipy.interpolate import RBFInterpolator
    from scipy.ndimage import median_filter
    C, H, W = data.shape
    box = max(8, max(H, W) // int(grid))
    lum = _lum(data)
    bg, rms = K.mesh_background(lum, box)
    bg = S.fill_mesh(bg)
    ny, nx = bg.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    pts = np.column_stack([(yy.ravel() + 0.5) / ny * 2 - 1, (xx.ravel() + 0.5) / nx * 2 - 1])

    def poly(p, deg):
        return np.stack([p[:, 0] ** i * p[:, 1] ** j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)

    # Une cellule trop brillante par rapport à une surface lisse contient un objet
    keep = np.isfinite(rms).ravel()
    v = bg.ravel().astype(float)
    texture = np.nan_to_num(rms.ravel(), nan=np.inf)
    keep &= texture < np.median(texture[keep]) * 1.6
    start = keep.copy()
    A = poly(pts, 2)
    if keep.sum() < 12:
        raise ProcessError("Fond de ciel introuvable : l'objet occupe tout le champ. Réduisez la grille ou augmentez la tolérance.")
    for _ in range(12):
        co = np.linalg.lstsq(A[keep], v[keep], rcond=None)[0]
        r = v - A @ co
        rk = r[keep]
        lowhalf = rk[rk <= np.median(rk)]
        sd = 1.4826 * np.median(np.abs(lowhalf - np.median(rk))) + 1e-9
        new = start & (r < tolerance * sd + np.median(rk)) & (r > np.median(rk) - 6 * sd)
        if new.sum() < 12 or (new == keep).all():
            break
        keep = new
    out = np.empty_like(data)
    for c in range(C):
        m = S.fill_mesh(K.mesh_background(data[c], box)[0]).astype(float)
        m = np.where(keep.reshape(ny, nx), m, np.nan)
        y = m.ravel()[keep]
        if model == "poly":
            n = int(degree)
            B = poly(pts, n)
            fit = B @ np.linalg.lstsq(B[keep], y, rcond=None)[0]
        else:
            sc = max(y.std(), 1e-12)
            f = RBFInterpolator(pts[keep], (y - y.mean()) / sc, kernel="thin_plate_spline", smoothing=10 ** (4 * smooth - 2), degree=1)
            fit = f(pts) * sc + y.mean()
        g = fit.reshape(ny, nx)
        if model != "poly":
            g = median_filter(g, 3, mode="nearest") if min(ny, nx) > 4 else g
        # Demi-cellule de bord extrapolée linéairement avant suréchantillonnage
        out[c] = _upsample_extrap(g, H, W)
    return out, keep.reshape(ny, nx)


def _upsample_extrap(g, H, W):
    ny, nx = g.shape
    p = np.pad(g, 1, mode="reflect", reflect_type="odd") if min(ny, nx) > 1 else np.pad(g, 1, mode="edge")
    by, bx = int(np.ceil(H / ny)), int(np.ceil(W / nx))
    # Coordonnées exactes : centre de cellule i en (i + 0,5)·H/ny
    from scipy.ndimage import map_coordinates
    sy, sx = max(1, by // 8), max(1, bx // 8)
    ys, xs = np.linspace(0, H - 1, max(2, H // sy)), np.linspace(0, W - 1, max(2, W // sx))
    c = np.meshgrid((ys + 0.5) * ny / H + 0.5, (xs + 0.5) * nx / W + 0.5, indexing="ij")
    f = map_coordinates(p, c, order=3, mode="nearest")
    # Puis bilinéaire jusqu'à la pleine résolution
    yi, xi = np.linspace(0, len(ys) - 1, H), np.linspace(0, len(xs) - 1, W)
    y0, x0 = np.minimum(yi.astype(int), len(ys) - 2), np.minimum(xi.astype(int), len(xs) - 2)
    fy, fx = (yi - y0)[:, None].astype(np.float32), (xi - x0)[None].astype(np.float32)
    f = f.astype(np.float32)
    rows = f[:, x0] * (1 - fx) + f[:, x0 + 1] * fx
    return rows[y0] * (1 - fy) + rows[y0 + 1] * fy


@process("gradient", "Extraction de gradient", "Linéaire",
         P("model", "Modèle", "rbf", choices={"rbf": "Spline (RBF)", "poly": "Polynôme"}), P("grid", "Grille (cellules)", 16, 6, 40, 0),
         P("smooth", "Lissage (spline)", 0.3, 0, 1), P("degree", "Degré (polynôme)", 2, 1, 4, 0),
         P("tolerance", "Tolérance", 2.0, 0.5, 6, 1, tip="Plus bas : protège mieux les nébulosités faibles."),
         P("mode", "Correction", "sub", choices={"sub": "Soustraction (pollution lumineuse)", "div": "Division (vignettage)"}),
         P("show", "Afficher le modèle", False), tip="Retire pollution lumineuse, lune et vignettage résiduel.", linear=True)
def _gradient(img, model, grid, smooth, degree, tolerance, mode, show):
    m, _ = background_model(img.data, model, grid, smooth, tolerance, degree)
    if show:
        img.data = m
        return img
    for c in range(len(m)):
        level = float(np.median(m[c]))
        img.data[c] = img.data[c] - m[c] + level if mode == "sub" else img.data[c] * (level / np.maximum(m[c], 1e-6))
    return img


@process("color", "Calibration des couleurs", "Linéaire", P("white", "Blanc de référence", "stars", choices={
    "stars": "Moyenne des étoiles", "none": "Fond de ciel seulement"}), P("neutral", "Neutraliser le fond", True),
    tip="Équilibre les canaux sur la couleur moyenne des étoiles du champ et rend le fond neutre.", linear=True)
def _color(img, white, neutral):
    d = img.data
    if d.shape[0] != 3:
        raise ProcessError("La calibration des couleurs demande une image couleur.")
    bgs = [_sigma(c)[0] for c in d]
    g = np.ones(3)
    if white == "stars":
        st = S.detect(_lum(d))
        fl = np.stack([K.aperture_flux(np.ascontiguousarray(c), st.x, st.y, max(2.5, 1.5 * st.fwhm)) for c in d]) if len(st) else np.empty((3, 0))
        peak = d.max(0)[np.rint(st.y).astype(int), np.rint(st.x).astype(int)] if len(st) else np.empty(0)
        ok = np.isfinite(fl).all(0) & (fl > 0).all(0) & (peak < 0.85)
        if ok.sum() < 10:
            raise ProcessError(f"Seulement {int(ok.sum())} étoiles non saturées mesurables, il en faut 10.")
        fl = fl[:, ok][:, :400]
        g = np.array([np.median(fl[1] / f) for f in fl])
        g /= g.max()                     # jamais > 1 : ne sature aucun canal
    level = float(np.mean([b * k for b, k in zip(bgs, g)]))
    for c in range(3):
        d[c] = (d[c] - bgs[c]) * g[c] + (level if neutral else bgs[c] * g[c])
    return img


def measure_psf(lum):
    st = S.detect(lum)
    if len(st) < 5:
        raise ProcessError("Pas assez d'étoiles pour mesurer la PSF : fixez la FWHM à la main.")
    st = st.take(slice(0, 200))
    a, b = float(np.median(st.fwhm_max)), float(np.median(st.fwhm_min))
    # Moyenne d'angles modulo 180°
    ang = 0.5 * np.angle(np.mean(np.exp(2j * st.angle)))
    return a, b, float(ang)


@process("deconv", "Déconvolution", "Linéaire", P("fwhm", "FWHM (0 = mesurée)", 0.0, 0, 12, 1), P("iterations", "Itérations", 20, 1, 100, 0),
         P("strength", "Intensité", 0.7), P("tv", "Régularisation", 0.004, 0, 0.05, 3, tip="Plus haut : moins de bruit amplifié."),
         P("protect", "Protection des étoiles", 0.7), P("shape", "Profil", "moffat", choices={"moffat": "Moffat", "gauss": "Gaussien"}),
         tip="Richardson-Lucy régularisé : resserre les étoiles et les détails de l'image linéaire.", linear=True)
def _deconv(img, fwhm, iterations, strength, tv, protect, shape):
    from scipy import fft
    lum = np.ascontiguousarray(_lum(img.data))
    fa, fb, ang = (fwhm, fwhm, 0.0) if fwhm > 0 else measure_psf(lum)
    H, W = lum.shape
    pad = int(np.ceil(4 * fa))
    bg, sd = _sigma(lum)
    base = bg - 8 * sd                      # positivité, sans étouffer le fond
    x = np.pad(np.maximum(lum - base, 1e-7), pad, mode="reflect").astype(np.float32)
    shp = tuple(fft.next_fast_len(n, True) for n in x.shape)
    y, z = (np.arange(n) - n // 2 for n in shp)
    Y, X = np.meshgrid(y, z, indexing="ij")
    u, v = X * np.cos(ang) + Y * np.sin(ang), -X * np.sin(ang) + Y * np.cos(ang)
    r2 = (2 * u / fa) ** 2 + (2 * v / fb) ** 2
    psf = 2.0 ** (-r2) if shape == "gauss" else (1 + (2 ** (1 / 3) - 1) * r2) ** -3.0
    psf = np.fft.ifftshift(psf / psf.sum()).astype(np.float32)
    F = fft.rfft2(psf, workers=-1)

    def conv(a, f):
        return fft.irfft2(fft.rfft2(a, shp, workers=-1) * f, shp, workers=-1)[: a.shape[0], : a.shape[1]]

    # Le remplissage à droite est nul : on compense les bords par la réponse à 1
    ones = np.maximum(conv(np.ones_like(x), F.conj()), 1e-3)
    e = x.copy()
    for _ in range(int(iterations)):
        ratio = x / np.maximum(conv(e, F), 1e-7)
        corr = conv(ratio, F.conj()) / ones
        if tv > 0:
            gy, gx = np.gradient(e)
            n = np.sqrt(gx * gx + gy * gy + (0.3 * sd) ** 2 + 1e-14)
            div = np.gradient(gy / n, axis=0) + np.gradient(gx / n, axis=1)
            corr = corr / np.clip(1 - tv * div, 0.5, 2)
        e = np.maximum(e * corr, 1e-7)
    new = e[pad:pad + H, pad:pad + W] + base
    # Anti-anneaux : interdit de creuser sous le minimum local d'origine
    from scipy.ndimage import minimum_filter
    r = max(3, int(round(fa)) | 1)
    floor = K.convolve_sep(minimum_filter(lum, r), S.gauss_kernel(max(fa / 2.355, 0.6)))
    new = np.maximum(new, np.minimum(floor, lum) - (1 - protect) * 3 * sd - 0.5 * sd)
    # Le fond, sans signal à restaurer, garde sa texture d'origine
    m = _smoothstep(K.convolve_sep(lum, S.gauss_kernel(1.0)), bg + 1.5 * sd, bg + 8 * sd) * strength
    # Cœurs quasi saturés : déconvolution sans objet
    m = m * (1 - protect * _smoothstep(lum, 0.6, 0.9))
    img.data = _rescale_lum(img.data - base, lum - base, lum + (new - lum) * m - base) + base if len(img.data) == 3 else (lum + (new - lum) * m)[None]
    return img


# ───────────────────────── Bruit et détails ─────────────────────────

def _wavelet_denoise(p, amount, scales, protect):
    details, res = starlet(p, scales)
    # Écart-type de chaque plan pour un bruit blanc unité (starlet B3)
    out = res
    snr_ref = None
    for j in range(scales - 1, -1, -1):
        w = details[j]
        sd = 1.4826 * float(np.median(np.abs(w[::2, ::2])))
        # Seuil doux type Wiener : préserve les fortes structures sans palier
        e = K.convolve_sep(w * w, S.gauss_kernel(1.0 * 2 ** min(j, 2)))
        t = (3.0 * amount * (1 if j < 3 else 0.7) * sd) ** 2
        g = np.maximum(e - sd * sd, 0) / (np.maximum(e - sd * sd, 0) + t + 1e-20)
        if snr_ref is not None and protect > 0:
            g = np.maximum(g, protect * snr_ref)
        out = out + w * (1 - amount * (1 - g))
        snr_ref = _smoothstep(g, 0.6, 0.95)
    return out


@process("denoise", "Réduction du bruit", "Bruit et détails", P("method", "Méthode", "wavelet", choices={
    "wavelet": "Ondelettes (rapide)", "nlm": "Moyennes non locales"}), P("amount", "Luminance", 0.7), P("chroma", "Couleur", 0.9),
    P("scales", "Échelles", 4, 1, 7, 0), P("protect", "Protection des détails", 0.5),
    tip="Utilisable avant ou après étirement. Le bruit coloré est traité à part.")
def _denoise(img, method, amount, chroma, scales, protect):
    d = img.data
    L = np.ascontiguousarray(_lum(d))
    # L'étirement automatique garde pour repère le bruit d'avant traitement
    img.meta["sky_sigma"] = max(img.meta.get("sky_sigma", 0.0), _sigma(L)[1])
    # Filtrer une étoile par échelles crée un anneau sombre autour d'elle : on
    # filtre le ciel seul (étoiles comblées), puis on remet les étoiles.
    mask, st = star_mask(L)

    def lumdn(p):
        if method == "wavelet":
            return _wavelet_denoise(p, amount, int(scales), protect)
        H, W = p.shape
        sg = S.noise(p)
        # Bruit local : après étirement ou avec le bruit de photons, il varie
        det, _ = starlet(p, 1)
        _, m = K.mesh_background(det[0], 48)
        m = np.clip(S.fill_mesh(m) / 0.89, 0.7 * sg, 3 * sg)
        q = K.nlm(p, K.upsample_mesh(m, H, W), 0.7, 6, 2)
        return p + (q - p) * amount

    def starsafe(p, fn, k):
        p = np.ascontiguousarray(p, np.float32)
        if not len(st):
            return fn(p)
        sky = np.ascontiguousarray(p + (_inpaint(p, mask, False) - p) * mask)
        star = p - sky
        # Autour du cœur, le résidu n'est que du bruit : atténué selon son relief
        e = K.convolve_sep(star, S.gauss_kernel(1.0)) ** 2
        t = (2.5 * k * S.noise(p)) ** 2
        return fn(sky) + star * (1 - k * (1 - e / (e + t + 1e-20)))

    if d.shape[0] == 1:
        img.data = starsafe(d[0], lumdn, amount)[None]
        return img
    newL = starsafe(L, lumdn, amount) if amount > 0 else L
    n = min(int(scales) + 1, 7)
    img.data = np.stack([newL + (starsafe(c - L, lambda q: _wavelet_denoise(q, chroma, n, 0.0), chroma) if chroma > 0 else c - L) for c in d])
    return img


@process("sharpen", "Netteté multi-échelle", "Bruit et détails", P("s1", "Détails 1 px", 0.0, -1, 3), P("s2", "Détails 2 px", 0.3, -1, 3),
         P("s3", "Détails 4 px", 0.3, -1, 3), P("s4", "Détails 8 px", 0.1, -1, 3), P("s5", "Détails 16 px", 0.0, -1, 3),
         P("mask", "Protection du fond", 0.8), tip="Renforce (ou atténue si négatif) chaque échelle d'ondelettes.")
def _sharpen(img, s1, s2, s3, s4, s5, mask):
    L = np.ascontiguousarray(_lum(img.data))
    det, res = starlet(L, 5)
    bg, sd = _sigma(L)
    m = 1 - mask + mask * _smoothstep(K.convolve_sep(L, S.gauss_kernel(2)), bg + 2 * sd, bg + 10 * sd)
    new = L.copy()
    for w, k in zip(det, (s1, s2, s3, s4, s5)):
        if k:
            new += w * k * m
    img.data = _rescale_lum(img.data, L, new)
    return img


@process("lhe", "Contraste local", "Bruit et détails", P("radius", "Rayon (px)", 64, 16, 256, 0), P("limit", "Limite de contraste", 2.0, 1, 6, 1),
         P("amount", "Intensité", 0.35), P("mask", "Protection du fond", 0.7), tip="Égalisation d'histogramme locale, sur image étirée.", linear=False)
def _lhe(img, radius, limit, amount, mask):
    L = np.ascontiguousarray(_lum(img.data))
    e = K.clahe(np.clip(L, 0, 1), int(radius), float(limit), 256)
    bg, sd = _sigma(L)
    m = amount * (1 - mask + mask * _smoothstep(L, bg + sd, bg + 6 * sd))
    img.data = _rescale_lum(img.data, L, L + (e - L) * m)
    return img


@process("hdr", "Compression HDR", "Bruit et détails", P("scales", "Échelles", 6, 3, 8, 0), P("amount", "Intensité", 0.5),
         tip="Fait ressortir la structure des zones brillantes (cœurs de M42, M31). Sur image étirée.", linear=False)
def _hdr(img, scales, amount):
    L = np.clip(np.ascontiguousarray(_lum(img.data)), 0, 1)
    base = starlet(L, int(scales))[1]
    med = float(np.median(base))
    # Comprime la composante à grande échelle au-dessus du fond
    b2 = med + (base - med) / (1 + amount * 3 * np.maximum(base - med, 0))
    img.data = _rescale_lum(img.data, L, np.clip(L - base + b2, 0, 1))
    return img


# ───────────────────────── Étirement ─────────────────────────

def _black(img):
    img.meta.pop("sky_sigma", None)
    img.meta["linear"] = False
    return img


@process("autostretch", "Étirement automatique", "Étirement", P("target", "Luminosité du fond", 0.18, 0.05, 0.5), P("shadows", "Point noir (σ)", -2.8, -6, 0, 1),
         P("linked", "Canaux liés", True, tip="Décoché : équilibre aussi les couleurs."), tip="Rend visible l'image linéaire en une étape.", linear=True)
def _autostretch(img, target, shadows, linked):
    img.data = apply_stf(img.data, autostretch_params(img.data, target, shadows, linked, img.meta.get("sky_sigma", 0.0)))
    return _black(img)


@process("histogram", "Niveaux", "Étirement", P("black", "Noirs", 0.0, 0, 1, 4), P("mid", "Demi-tons", 0.5, 0.0005, 0.9995, 4), P("white", "Blancs", 1.0, 0, 1, 4))
def _histogram(img, black, mid, white):
    if white <= black:
        raise ProcessError("Les blancs doivent être supérieurs aux noirs.")
    img.data = mtf(np.clip((img.data - black) / (white - black), 0, 1), mid)
    return _black(img) if abs(mid - 0.5) > 1e-6 else img


@process("asinh", "Étirement asinh (couleurs)", "Étirement", P("stretch", "Intensité", 100.0, 1, 1000, 0), P("black", "Point noir (σ)", -2.0, -6, 3, 1),
         tip="Étire la luminance et conserve les rapports de couleur : étoiles bien colorées.", linear=True)
def _asinh(img, stretch, black):
    d = img.data
    stats = [_sigma(c) for c in d]
    b0 = min(s[0] + black * s[1] for s in stats)
    x = np.clip((d - b0) / (1 - b0), 0, None)
    L = np.maximum(_lum(x), 1e-9)
    k = np.arcsinh(stretch * L) / (np.arcsinh(stretch) * L)
    x = x * k[None]
    # Désature vers le blanc au lieu d'écrêter un seul canal
    mx = x.max(0)
    over = mx > 1
    if over.any():
        l = np.minimum(L * k, 1)
        f = np.where(over, (1 - l) / np.maximum(mx - l, 1e-9), 1).astype(np.float32)
        x = l[None] + (x - l[None]) * f[None]
    img.data = np.clip(x, 0, 1)
    return _black(img)


def ghs_curve(x, D, b, SP, LP, HP):
    """Transformation hyperbolique généralisée (Payne & Cranfield), normalisée [0, 1]."""
    if D <= 0:
        return x

    def q(t):                            # primitive de la courbe de base, t >= 0
        if b == -1:
            return np.log1p(D * t)
        if b < 0:
            return (1 - (1 - b * D * t) ** ((b + 1) / b)) / (D * (b + 1)) * D
        if b == 0:
            return 1 - np.exp(-D * t)
        return 1 - (1 + D * b * t) ** (-1 / b)

    def dq(t):
        if b == -1:
            return D / (1 + D * t)
        if b < 0:
            return D * (1 - b * D * t) ** (1 / b)
        if b == 0:
            return D * np.exp(-D * t)
        return D * (1 + D * b * t) ** (-(1 + b) / b)

    def f(x):
        x = np.asarray(x, np.float64)
        y = np.where(x < SP, -q(np.maximum(SP - x, 0)), q(np.maximum(x - SP, 0)))
        lo = -q(SP - LP) + dq(SP - LP) * (x - LP)
        hi = q(HP - SP) + dq(HP - SP) * (x - HP)
        return np.where(x < LP, lo, np.where(x > HP, hi, y))
    a, z = f(0.0), f(1.0)
    return (f(x) - a) / (z - a)


@process("ghs", "Étirement hyperbolique (GHS)", "Étirement", P("D", "Intensité ln(D+1)", 3.0, 0, 12), P("b", "Concentration b", 0.0, -5, 15, 1),
         P("sp", "Point de symétrie (0 = fond)", 0.0, 0, 1, 4), P("lp", "Protection ombres", 0.0, 0, 1, 4), P("hp", "Protection hautes lumières", 1.0, 0, 1, 4),
         tip="Contrôle fin : concentre le contraste autour du point de symétrie.")
def _ghs(img, D, b, sp, lp, hp):
    if sp <= 0:
        sp = float(np.clip(_sigma(_lum(img.data))[0], 0, 1))
    lp, hp = min(lp, sp), max(hp, sp)
    # Courbe tabulée, échantillonnage resserré près de SP où la pente est forte
    t = np.linspace(-1, 1, 65537)
    g = np.sort(np.clip(np.concatenate([sp + t ** 5, np.linspace(0, 1, 4097), [0, 1]]), 0, 1))
    y = ghs_curve(g, float(np.expm1(D)), float(b), sp, lp, hp)
    img.data = np.interp(np.clip(img.data, 0, 1), g, y)
    return _black(img)


@process("curves", "Courbes", "Étirement", P("shadows", "Ombres", 0.0, -1, 1), P("mids", "Tons moyens", 0.0, -1, 1), P("highs", "Hautes lumières", 0.0, -1, 1),
         P("contrast", "Contraste (S)", 0.0, -1, 1), linear=False)
def _curves(img, shadows, mids, highs, contrast):
    from scipy.interpolate import PchipInterpolator
    L = np.clip(_lum(img.data), 0, 1)
    p = float(np.clip(np.median(L), 0.05, 0.4))
    xs = np.array([0, p * 0.6, p + (1 - p) * 0.25, p + (1 - p) * 0.65, 1])
    ys = xs + np.array([0, 0.5 * xs[1] * shadows - 0.35 * xs[1] * contrast, 0.12 * mids, 0.1 * highs + 0.08 * contrast, 0])
    ys = np.maximum.accumulate(np.clip(ys, 0, 1))
    f = PchipInterpolator(xs, ys)(np.linspace(0, 1, 4096))
    img.data = np.interp(np.clip(img.data, 0, 1), np.linspace(0, 1, 4096), f)
    return img


# ───────────────────────── Couleur ─────────────────────────

@process("scnr", "Retirer la dominante verte", "Couleur", P("amount", "Intensité", 1.0), tip="SCNR neutre moyen : limite le vert à la moyenne rouge/bleu.")
def _scnr(img, amount):
    d = img.data
    if d.shape[0] != 3:
        raise ProcessError("Ce traitement demande une image couleur.")
    g = np.minimum(d[1], 0.5 * (d[0] + d[2]))
    d = d.copy()
    d[1] += (g - d[1]) * amount
    img.data = d
    return img


@process("saturation", "Saturation", "Couleur", P("amount", "Saturation", 0.4, -1, 3), P("mask", "Protection du fond", 0.8),
         P("hue", "Teintes", "all", choices={"all": "Toutes", "red": "Rouges (Hα)", "blue": "Bleus (OIII, réflexion)", "yellow": "Jaunes / orangés"}), linear=False)
def _saturation(img, amount, mask, hue):
    d = img.data
    if d.shape[0] != 3:
        raise ProcessError("La saturation demande une image couleur.")
    L = _lum(d)
    bg, sd = _sigma(L)
    m = 1 - mask + mask * _smoothstep(L, bg + sd, bg + 6 * sd)
    if hue != "all":
        a = np.arctan2(np.sqrt(3) * (d[1] - d[2]), 2 * d[0] - d[1] - d[2])
        c = {"red": 0.0, "yellow": np.pi / 4, "blue": -2.4}[hue]
        dist = np.abs((a - c + np.pi) % (2 * np.pi) - np.pi)
        m = m * _smoothstep(-dist, -1.2, -0.4)
    # Saturation bornée canal par canal pour rester dans [0, 1] sans virer de teinte
    diff = d - L[None]
    k = 1 + amount * m
    head = np.where(diff > 0, (1 - L[None]) / np.maximum(diff, 1e-6), L[None] / np.maximum(-diff, 1e-6)).min(0)
    img.data = L[None] + diff * np.maximum(np.minimum(k, np.maximum(head, 1)), 0)[None]
    return img


# ───────────────────────── Étoiles ─────────────────────────

def star_mask(lum, grow=1.0):
    """Masque [0, 1] des étoiles ; rayon selon l'éclat, borné par le profil réel."""
    st = S.detect(lum, nsigma=4, limit=20000, saturation=0.98)
    H, W = lum.shape
    mask = np.zeros((H, W), np.float32)
    if not len(st):
        return mask, st
    bg, sd = _sigma(lum)
    sd = max(sd, 1e-5)
    f = st.fwhm
    for x, y, a, fw in zip(st.x, st.y, st.amp, np.sqrt(st.fwhm_max * st.fwhm_min)):
        # Rayon où un profil de Moffat (β = 3) retombe sous le bruit
        r = 0.5 * fw / np.sqrt(2 ** (1 / 3) - 1) * np.sqrt(max((a / (0.7 * sd)) ** (1 / 3) - 1, 0.3)) * grow
        r = min(max(r, 0.9 * f), 30 * f)
        R = int(r + 3)
        y0, y1, x0, x1 = max(0, int(y) - R), min(H, int(y) + R + 1), max(0, int(x) - R), min(W, int(x) + R + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d = np.sqrt((yy - y) ** 2 + (xx - x) ** 2)
        np.maximum(mask[y0:y1, x0:x1], np.clip(r + 1 - d, 0, 1), out=mask[y0:y1, x0:x1])
    return mask, st


def _inpaint(p, mask, grain=True):
    """Comble les zones masquées par pyramide pondérée, puis rend le grain du fond (`grain`)."""
    w = (mask < 0.05).astype(np.float32)
    levels, a, b = [], p * w, w
    while min(a.shape) > 8 and len(levels) < 9:
        levels.append((a, b))
        k = S.gauss_kernel(1.0)
        a, b = K.convolve_sep(np.ascontiguousarray(a), k)[::2, ::2], K.convolve_sep(np.ascontiguousarray(b), k)[::2, ::2]
        a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    out = a / np.maximum(b, 1e-6)
    for a, b in reversed(levels):
        H, W = a.shape
        yi, xi = np.clip(np.arange(H) / 2, 0, out.shape[0] - 1), np.clip(np.arange(W) / 2, 0, out.shape[1] - 1)
        y0, x0 = yi.astype(int), xi.astype(int)
        y1, x1 = np.minimum(y0 + 1, out.shape[0] - 1), np.minimum(x0 + 1, out.shape[1] - 1)
        fy, fx = (yi - y0)[:, None].astype(np.float32), (xi - x0)[None].astype(np.float32)
        r0, r1 = out[y0], out[y1]
        up = (r0[:, x0] * (1 - fx) + r0[:, x1] * fx) * (1 - fy) + (r1[:, x0] * (1 - fx) + r1[:, x1] * fx) * fy
        c = np.clip(b, 0, 1)
        out = up * (1 - c) + a / np.maximum(b, 1e-6) * c
    if not grain:
        return out.astype(np.float32)
    rng = np.random.default_rng(0)
    return out + rng.normal(0, 1, p.shape).astype(np.float32) * S.noise(p)


def split_stars(img: Image, grow=1.0) -> tuple[Image, Image]:
    """(sans étoiles, étoiles seules), leur somme redonnant l'image."""
    mask, st = star_mask(np.ascontiguousarray(_lum(img.data)), grow)
    if not len(st):
        raise ProcessError("Aucune étoile détectée.")
    less = np.stack([c + (_inpaint(np.ascontiguousarray(c), mask) - c) * mask for c in img.data])
    # Ne jamais ajouter de lumière : une étoile est toujours plus brillante que le fond
    less = np.where(mask[None] > 0, np.minimum(less, img.data + 3 * np.array([S.noise(c) for c in img.data])[:, None, None]), less).astype(np.float32)
    return Image(less, _copy_meta(img.meta)), Image(img.data - less, _copy_meta(img.meta))


@process("starless", "Retirer / isoler les étoiles", "Étoiles", P("output", "Résultat", "starless", choices={"starless": "Image sans étoiles", "stars": "Étoiles seules"}),
         P("grow", "Rayon", 1.0, 0.5, 2.5), tip="Méthode classique par comblement, sans IA : convient aux champs peu denses.")
def _starless(img, output, grow):
    a, b = split_stars(img, grow)
    return a if output == "starless" else b


@process("starreduce", "Réduire les étoiles", "Étoiles", P("amount", "Intensité", 0.5), P("grow", "Rayon", 1.0, 0.5, 2.5),
         tip="Rétrécit les étoiles pour dégager la nébuleuse. Sur image étirée.", linear=False)
def _starreduce(img, amount, grow):
    less, _ = split_stars(img, grow)
    a, b = np.clip(img.data, 0, 1), np.clip(less.data, 0, 1)
    # Recomposition « écran » avec des étoiles assombries dans les tons moyens
    star = 1 - (1 - a) / np.maximum(1 - b, 1e-4)
    star = mtf(np.clip(star, 0, 1), 0.5 + 0.4 * amount)
    img.data = 1 - (1 - b) * (1 - star)
    return img


# ───────────────────── Combinaison de canaux ─────────────────────

PALETTES = {"rgb": ("RVB", ("R", "V", "B")), "sho": ("SHO (Hubble)", ("SII", "Hα", "OIII")), "hoo": ("HOO", ("Hα", "OIII")), "lrgb": ("Luminance + couleur", ("L", "Couleur"))}


def combine(palette: str, images: list[Image]) -> Image:
    """Assemble des images alignées selon une palette."""
    if palette not in PALETTES:
        raise ProcessError(f"Palette inconnue : {palette}")
    names = PALETTES[palette][1]
    if len(images) != len(names):
        raise ProcessError(f"Cette palette demande {len(names)} images : {', '.join(names)}")
    shp = {i.shape[1:] for i in images}
    if len(shp) > 1:
        raise ProcessError(f"Les images n'ont pas les mêmes dimensions : {sorted(shp)}. Empilez-les ensemble pour les aligner.")
    meta = _copy_meta(images[0].meta)
    meta["history"] = [f"Combinaison {palette}"]
    meta["filter"] = ""
    if palette == "lrgb":
        if images[1].shape[0] != 3:
            raise ProcessError("La seconde image doit être en couleurs.")
        if any(i.meta.get("linear") for i in images):
            raise ProcessError("Étirez la luminance et l'image couleur avant de les combiner.")
        L, d = _lum(images[0].data), images[1].data
        return Image(np.clip(_rescale_lum(d, _lum(d), L), 0, 1).astype(np.float32), meta)
    ch = [_lum(i.data) for i in images]
    if palette == "hoo":
        ch = [ch[0], ch[1], ch[1]]
    return Image(np.stack(ch).astype(np.float32), meta)


def auto_recipe(img: Image, denoise=0.7, deconv=True, target=0.18, saturation=0.5) -> list[dict]:
    """Chaîne guidée : de l'image empilée linéaire à une image finie."""
    color = img.shape[0] == 3
    steps = [{"id": "autocrop"}, {"id": "gradient"}]
    if color:
        steps.append({"id": "color"})
    if deconv:
        steps.append({"id": "deconv", "strength": 0.6})
    if denoise > 0:
        steps.append({"id": "denoise", "amount": denoise})
    steps.append({"id": "autostretch", "target": target, "shadows": -3.5})
    if color:
        steps += [{"id": "scnr", "amount": 0.8}, {"id": "saturation", "amount": saturation}]
    steps.append({"id": "curves", "contrast": 0.3})
    return steps


def auto_process(img: Image, progress=None, log=print, **kw) -> Image:
    """Applique la chaîne guidée ; une étape impossible sur ce champ est sautée et signalée."""
    steps = auto_recipe(img, **kw)
    for i, st in enumerate(steps):
        st = dict(st)
        pid = st.pop("id")
        if progress:
            progress(i / len(steps), PROCESSES[pid].label)
        try:
            img = apply(img, pid, **st)
            log(f"✓ {PROCESSES[pid].label}")
        except ProcessError as e:
            log(f"⚠ {PROCESSES[pid].label} ignorée : {e}")
    if progress:
        progress(1.0, "Terminé")
    return img
