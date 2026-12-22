"""Noyaux de calcul compilés (Numba, multi-cœurs).

Règle importante : ces fonctions sont parallèles et ne doivent être appelées que
depuis UN thread à la fois (certaines couches de threads de Numba ne sont pas
réentrantes). L'interface graphique passe donc toujours par son unique worker.

Les pixels sans donnée valent NaN ; fastmath est par conséquent interdit ici.
"""
import math

import numpy as np
from numba import njit, prange

PAR = dict(parallel=True, cache=True, nogil=True)
SEQ = dict(cache=True, nogil=True)
# Réassociation des sommes seulement (vectorisation) : les NaN restent respectés
FAST = dict(PAR, fastmath={"reassoc", "contract"})


# ───────────────────────── Outils ─────────────────────────

@njit(**SEQ)
def _median_sorted(a, n):
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


@njit(**SEQ)
def _sort(a, n):
    """Tri en place des n premiers éléments (insertion si petit, sinon np.sort)."""
    if n > 48:
        a[:n] = np.sort(a[:n])
        return
    for i in range(1, n):
        v = a[i]
        j = i - 1
        while j >= 0 and a[j] > v:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = v


@njit(**FAST)
def convolve_sep(img, k):
    """Convolution séparable (noyau symétrique k), bords en miroir."""
    h, w = img.shape
    r = len(k) // 2
    tmp = np.empty((h, w), np.float32)
    out = np.empty((h, w), np.float32)
    for y in prange(h):
        for x in range(w):
            s = 0.0
            if r <= x < w - r:
                for i in range(-r, r + 1):
                    s += img[y, x + i] * k[i + r]
            else:
                for i in range(-r, r + 1):
                    xx = x + i
                    while xx < 0 or xx >= w:
                        xx = -xx if xx < 0 else 2 * w - 2 - xx
                    s += img[y, xx] * k[i + r]
            tmp[y, x] = s
    for y in prange(h):
        acc = np.zeros(w)
        for i in range(-r, r + 1):
            yy = y + i
            while yy < 0 or yy >= h:
                yy = -yy if yy < 0 else 2 * h - 2 - yy
            c = k[i + r]
            for x in range(w):
                acc[x] += tmp[yy, x] * c
        for x in range(w):
            out[y, x] = acc[x]
    return out


@njit(**FAST)
def atrous(img, step):
    """Lissage B3-spline à trous (un niveau de transformée starlet)."""
    h, w = img.shape
    k0, k1, k2 = 6.0 / 16, 4.0 / 16, 1.0 / 16
    tmp = np.empty((h, w), np.float32)
    out = np.empty((h, w), np.float32)

    def m(i, n):
        while i < 0 or i >= n:
            i = -i if i < 0 else 2 * n - 2 - i
        return i

    s2 = 2 * step
    for y in prange(h):
        for x in range(w):
            if s2 <= x < w - s2:
                a, b, c, d = x - step, x + step, x - s2, x + s2
            else:
                a, b, c, d = m(x - step, w), m(x + step, w), m(x - s2, w), m(x + s2, w)
            tmp[y, x] = k0 * img[y, x] + k1 * (img[y, a] + img[y, b]) + k2 * (img[y, c] + img[y, d])
    for y in prange(h):
        a, b, c, d = m(y - step, h), m(y + step, h), m(y - s2, h), m(y + s2, h)
        for x in range(w):
            out[y, x] = k0 * tmp[y, x] + k1 * (tmp[a, x] + tmp[b, x]) + k2 * (tmp[c, x] + tmp[d, x])
    return out


@njit(**SEQ)
def _cell_stats(img, y0, y1, x0, x1, samples):
    """Médiane écrêtée et MAD d'une cellule.

    Volontairement hors de la boucle parallèle : Numba y partagerait les tableaux
    temporaires entre threads, et le résultat varierait d'un appel à l'autre.
    """
    st = max(1, int(math.sqrt((y1 - y0) * (x1 - x0) / samples)))
    a = np.empty(((y1 - y0) // st + 1) * ((x1 - x0) // st + 1), np.float64)
    n = 0
    for y in range(y0, y1, st):
        for x in range(x0, x1, st):
            v = img[y, x]
            if not math.isnan(v):
                a[n] = v
                n += 1
    if n < 8:
        return np.nan, np.nan
    a = np.sort(a[:n])
    lo, hi = 0, n                 # intervalle trié conservé
    med, sig = 0.0, 0.0
    for _ in range(5):
        k = hi - lo
        med = _median_sorted(a[lo:hi], k)
        # MAD : on retire les plus grands écarts, qui sont aux deux extrémités
        i, j = lo, hi - 1
        for _ in range(k - (k // 2 + 1)):
            if med - a[i] > a[j] - med:
                i += 1
            else:
                j -= 1
        sig = 1.4826 * max(med - a[i], a[j] - med)
        l0, h0 = lo, hi
        while a[lo] < med - 2.5 * sig - 1e-12:
            lo += 1
        while a[hi - 1] > med + 2.5 * sig + 1e-12:
            hi -= 1
        if (lo == l0 and hi == h0) or hi - lo < 8:
            break
    return med, sig


@njit(**PAR)
def mesh_background(img, box):
    """Fond (médiane écrêtée) et bruit (MAD) sur une grille de cellules."""
    h, w = img.shape
    ny, nx = max(1, int(round(h / box))), max(1, int(round(w / box)))
    bg = np.empty((ny, nx), np.float32)
    rms = np.empty((ny, nx), np.float32)
    samples = 1500.0 if box <= 64 else 4000.0
    for j in prange(ny):
        for i in range(nx):
            bg[j, i], rms[j, i] = _cell_stats(img, j * h // ny, (j + 1) * h // ny, i * w // nx, (i + 1) * w // nx, samples)
    return bg, rms


@njit(**PAR)
def upsample_mesh(mesh, h, w):
    """Interpolation bicubique (Catmull-Rom) d'une grille vers l'image."""
    ny, nx = mesh.shape
    out = np.empty((h, w), np.float32)

    def cw(t):
        return (((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0,
                ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t)

    ix = np.empty(w, np.int64)
    wx = np.empty((w, 4))
    for x in range(w):
        # Extrapolation constante au-delà du centre des cellules de bord
        gx = min(max((x + 0.5) * nx / w - 0.5, 0.0), nx - 1.0)
        ix[x] = int(gx)
        wx[x, 0], wx[x, 1], wx[x, 2], wx[x, 3] = cw(gx - ix[x])
    for y in prange(h):
        gy = min(max((y + 0.5) * ny / h - 0.5, 0.0), ny - 1.0)
        iy = int(gy)
        wy = cw(gy - iy)
        line = np.zeros(nx)
        for j in range(4):
            jj = min(max(iy + j - 1, 0), ny - 1)
            for i in range(nx):
                line[i] += wy[j] * mesh[jj, i]
        for x in range(w):
            s = 0.0
            for i in range(4):
                s += wx[x, i] * line[min(max(ix[x] + i - 1, 0), nx - 1)]
            out[y, x] = s
    return out


# ───────────────────── Prétraitement ──────────────────────

@njit(**PAR)
def calibrate_plane(img, dark, flat, dark_scale, bias):
    """img <- (img - bias - k·(dark - bias)) / flat, en place."""
    h, w = img.shape
    for y in prange(h):
        for x in range(w):
            b = bias[y, x]
            f = flat[y, x]
            v = img[y, x] - b - dark_scale * (dark[y, x] - b)
            img[y, x] = v / f if f > 0.05 else v


@njit(**SEQ)
def _adjacent_excess(img, y, x):
    """Excès moyen des 4 pixels contigus sur leur propre fond de même couleur."""
    h, w = img.shape
    nb = np.empty(8)
    s, m = 0.0, 0
    for q in range(4):
        ay = y + (q == 1) - (q == 0)
        ax = x + (q == 3) - (q == 2)
        if not (0 <= ay < h and 0 <= ax < w):
            continue
        n = 0
        for dy in (-2, 0, 2):
            for dx in (-2, 0, 2):
                yy, xx = ay + dy, ax + dx
                # On écarte les voisins contigus au pixel testé : même étoile
                if (dy or dx) and abs(yy - y) + abs(xx - x) > 1 and 0 <= yy < h and 0 <= xx < w:
                    nb[n] = img[yy, xx]
                    n += 1
        if n:
            _sort(nb, n)
            s += img[ay, ax] - _median_sorted(nb, n)
            m += 1
    return s / max(m, 1)


@njit(**PAR)
def cosmetic(img, step, hot, cold):
    """Correction des pixels chauds/froids, contre les 8 voisins de même couleur.

    Un cœur d'étoile est protégé : on exige que le pixel dépasse nettement son
    voisin le plus brillant, ce que la PSF d'une étoile échantillonnée interdit.
    """
    h, w = img.shape
    out = img.copy()
    count = np.zeros(h, np.int64)
    for y in prange(h):
        nb = np.empty(8)
        dv = np.empty(8)
        for x in range(w):
            n = 0
            for dy in (-step, 0, step):
                for dx in (-step, 0, step):
                    if dy == 0 and dx == 0:
                        continue
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w:
                        nb[n] = img[yy, xx]
                        n += 1
            if n < 3:
                continue
            v = img[y, x]
            mn, mx = nb[0], nb[0]
            for i in range(1, n):
                mn, mx = min(mn, nb[i]), max(mx, nb[i])
            if mn <= v <= mx:
                continue
            _sort(nb, n)
            med = _median_sorted(nb, n)
            if v > nb[n - 1]:
                if hot <= 0:
                    continue
            elif v < nb[0]:
                if cold <= 0:
                    continue
            else:
                continue
            for i in range(n):
                dv[i] = abs(nb[i] - med)
            _sort(dv, n)
            sig = 1.4826 * _median_sorted(dv, n) + 1e-7
            if not ((v > med + hot * sig and v - med > 3.0 * (nb[n - 1] - med)) or
                    (v < med - cold * sig and med - v > 3.0 * (med - nb[0]))):
                continue
            # Sur une mosaïque de Bayer les voisins de même couleur sont à 2 px :
            # une étoile fine y ressemble à un pixel chaud. Elle éclaire en
            # revanche les 4 pixels contigus (autres couleurs), pas un défaut.
            if step == 2 and v > med and _adjacent_excess(img, y, x) > 0.04 * (v - med) + 0.5 * sig:
                continue
            out[y, x] = med
            count[y] += 1
    return out, count.sum()


@njit(**PAR)
def debayer_edge(m, cfa):
    """Dématriçage adaptatif aux contours (Hamilton-Adams + différences de couleur).

    cfa : tableau 2x2 des indices de canal (0=R, 1=V, 2=B).
    """
    h, w = m.shape
    out = np.empty((3, h, w), np.float32)

    def r(i, n):
        return -i if i < 0 else (2 * n - 2 - i if i >= n else i)

    for y in prange(h):
        ym, yp, ym2, yp2 = r(y - 1, h), r(y + 1, h), r(y - 2, h), r(y + 2, h)
        for x in range(w):
            c = m[y, x]
            if cfa[y & 1, x & 1] == 1:
                out[1, y, x] = c
                continue
            xm, xp, xm2, xp2 = r(x - 1, w), r(x + 1, w), r(x - 2, w), r(x + 2, w)
            lh = 2 * c - m[y, xm2] - m[y, xp2]
            lv = 2 * c - m[ym2, x] - m[yp2, x]
            gh = 0.5 * (m[y, xm] + m[y, xp]) + 0.25 * lh
            gv = 0.5 * (m[ym, x] + m[yp, x]) + 0.25 * lv
            dh = abs(m[y, xm] - m[y, xp]) + abs(lh)
            dv = abs(m[ym, x] - m[yp, x]) + abs(lv)
            # Pondération continue : évite les labyrinthes dans le bruit
            wh, wv = 1.0 / (dh * dh + 1e-12), 1.0 / (dv * dv + 1e-12)
            g = (wh * gh + wv * gv) / (wh + wv)
            lo = min(m[y, xm], m[y, xp], m[ym, x], m[yp, x])
            hi = max(m[y, xm], m[y, xp], m[ym, x], m[yp, x])
            # Marge : au cœur d'une étoile le vert dépasse vraiment ses 4 voisins
            mg = 0.5 * (hi - lo)
            out[1, y, x] = min(max(g, lo - mg), hi + mg)
    for y in prange(h):
        ym, yp = r(y - 1, h), r(y + 1, h)
        for x in range(w):
            xm, xp = r(x - 1, w), r(x + 1, w)
            here = cfa[y & 1, x & 1]
            g = out[1, y, x]
            for ch in (0, 2):
                if here == ch:
                    out[ch, y, x] = m[y, x]
                elif here == 1:
                    if cfa[y & 1, (x + 1) & 1] == ch:
                        d = (m[y, xm] - out[1, y, xm]) + (m[y, xp] - out[1, y, xp])
                    else:
                        d = (m[ym, x] - out[1, ym, x]) + (m[yp, x] - out[1, yp, x])
                    out[ch, y, x] = g + 0.5 * d
                else:
                    d = (m[ym, xm] - out[1, ym, xm]) + (m[ym, xp] - out[1, ym, xp]) + \
                        (m[yp, xm] - out[1, yp, xm]) + (m[yp, xp] - out[1, yp, xp])
                    out[ch, y, x] = g + 0.25 * d
    return out


# ───────────────────────── Étoiles ─────────────────────────

@njit(**SEQ)
def _solve(A, b, n):
    """Élimination de Gauss avec pivot, en place. Retourne False si singulier."""
    for i in range(n):
        p = i
        for j in range(i + 1, n):
            if abs(A[j, i]) > abs(A[p, i]):
                p = j
        if abs(A[p, i]) < 1e-30:
            return False
        if p != i:
            for k in range(n):
                A[i, k], A[p, k] = A[p, k], A[i, k]
            b[i], b[p] = b[p], b[i]
        for j in range(i + 1, n):
            f = A[j, i] / A[i, i]
            for k in range(i, n):
                A[j, k] -= f * A[i, k]
            b[j] -= f * b[i]
    for i in range(n - 1, -1, -1):
        for k in range(i + 1, n):
            b[i] -= A[i, k] * b[k]
        b[i] /= A[i, i]
    return True


@njit(**PAR)
def find_peaks(conv, thr, border):
    """Maxima locaux 5x5 au-dessus du seuil (carte). Retourne un masque."""
    h, w = conv.shape
    out = np.zeros((h, w), np.bool_)
    for y in prange(border, h - border):
        for x in range(border, w - border):
            v = conv[y, x]
            if not v > thr[y, x]:
                continue
            ok = True
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if dy == 0 and dx == 0:
                        continue
                    q = conv[y + dy, x + dx]
                    if q > v or (q == v and (dy < 0 or (dy == 0 and dx < 0))):
                        ok = False
                        break
                if not ok:
                    break
            out[y, x] = ok
    return out


@njit(**PAR)
def fit_stars(img, ys, xs, r):
    """Ajuste une gaussienne elliptique (Levenberg-Marquardt) par étoile.

    Sortie par étoile : x, y, amplitude, flux, fwhm_max, fwhm_min, angle, rmse
    relatif ; rmse < 0 si l'ajustement a échoué. L'image est sans fond de ciel.
    """
    h, w = img.shape
    n = len(ys)
    res = np.zeros((n, 8))
    for s in prange(n):
        res[s, 7] = -1.0
        cy, cx = ys[s], xs[s]
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        amp = img[cy, cx]
        if not amp > 0:
            continue
        # exp(-(a·dx² + 2b·dx·dy + c·dy²)/2) ; départ selon l'aire à mi-hauteur
        cnt = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                if img[y, x] > 0.5 * amp:
                    cnt += 1
        s2 = max(cnt / math.pi, 0.6) / 1.386
        p = np.array([amp, float(cx), float(cy), 1 / s2, 0.0, 1 / s2, 0.0])
        lam = 1e-2
        J = np.empty(7)
        A = np.empty((7, 7))
        M = np.empty((7, 7))
        g = np.empty(7)
        best = np.inf
        q = p.copy()
        for it in range(30):
            chi = 0.0
            A2 = np.zeros((7, 7))
            g2 = np.zeros(7)
            for y in range(y0, y1):
                for x in range(x0, x1):
                    dx, dy = x - q[1], y - q[2]
                    e = math.exp(-min(max(0.5 * (q[3] * dx * dx + 2 * q[4] * dx * dy + q[5] * dy * dy), -5.0), 60.0))
                    ae = q[0] * e
                    d = img[y, x] - ae - q[6]
                    chi += d * d
                    J[0] = e
                    J[1] = ae * (q[3] * dx + q[4] * dy)
                    J[2] = ae * (q[4] * dx + q[5] * dy)
                    J[3] = -0.5 * ae * dx * dx
                    J[4] = -ae * dx * dy
                    J[5] = -0.5 * ae * dy * dy
                    J[6] = 1.0
                    for i in range(7):
                        g2[i] += J[i] * d
                        for j in range(i + 1):
                            A2[i, j] += J[i] * J[j]
            if chi < best:
                done = best - chi < 1e-4 * chi
                best = chi
                p[:] = q
                A[:] = A2
                g[:] = g2
                lam = max(lam * 0.2, 1e-9)
                if done:
                    break
            else:
                lam *= 8
                if lam > 1e8:
                    break
            for i in range(7):
                for j in range(7):
                    M[i, j] = A[i, j] if j <= i else A[j, i]
                M[i, i] += lam * M[i, i] + 1e-20
            step = g.copy()
            if not _solve(M, step, 7):
                break
            q = p + step
        a, b, c = p[3], p[4], p[5]
        det = a * c - b * b
        if not (det > 0 and a > 0 and p[0] > 0) or abs(p[1] - cx) > 3 or abs(p[2] - cy) > 3:
            continue
        t = math.sqrt(0.25 * (a - c) ** 2 + b * b)
        l1, l2 = 0.5 * (a + c) - t, 0.5 * (a + c) + t
        if l1 <= 0:
            continue
        res[s, 0], res[s, 1], res[s, 2] = p[1], p[2], p[0]
        res[s, 3] = 2 * math.pi * p[0] / math.sqrt(det)
        res[s, 4], res[s, 5] = 2.3548 / math.sqrt(l1), 2.3548 / math.sqrt(l2)
        res[s, 6] = 0.5 * math.atan2(-2 * b, c - a)
        res[s, 7] = math.sqrt(best / ((y1 - y0) * (x1 - x0))) / p[0]
    return res


@njit(**PAR)
def aperture_flux(img, xs, ys, r):
    """Flux d'ouverture, fond local = médiane d'un anneau. NaN si hors champ."""
    h, w = img.shape
    out = np.full(len(xs), np.nan)
    R = int(math.ceil(2.5 * r)) + 1
    for s in prange(len(xs)):
        cx, cy = xs[s], ys[s]
        ix, iy = int(round(cx)), int(round(cy))
        if ix < R or iy < R or ix >= w - R or iy >= h - R:
            continue
        ring = np.empty((2 * R + 1) ** 2)
        n, tot, area, bad = 0, 0.0, 0.0, False
        for y in range(iy - R, iy + R + 1):
            for x in range(ix - R, ix + R + 1):
                v = img[y, x]
                if math.isnan(v):
                    bad = True
                    break
                d = math.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                f = min(max(r + 0.5 - d, 0.0), 1.0)
                tot += f * v
                area += f
                if 1.6 * r < d < 2.5 * r:
                    ring[n] = v
                    n += 1
            if bad:
                break
        if not bad and n > 5:
            out[s] = tot - area * np.median(ring[:n])
    return out


# ───────────────── Transformation géométrique ──────────────
# Modèle : 2 x 10 coefficients de polynôme (degré ≤ 3) + dénominateur projectif.
# T a la forme (3, 10) ; ordre des monômes : 1 x y x² xy y² x³ x²y xy² y³.
# Les coordonnées d'entrée sont normalisées par `norm` = (cx, cy, échelle).

@njit(**SEQ)
def _apply(T, norm, x, y):
    u, v = (x - norm[0]) * norm[2], (y - norm[1]) * norm[2]
    d = T[2, 0] + T[2, 1] * u + T[2, 2] * v
    X = T[0, 0] + T[0, 1] * u + T[0, 2] * v
    Y = T[1, 0] + T[1, 1] * u + T[1, 2] * v
    if T[2, 3] != 0:        # drapeau « termes non linéaires présents »
        uu, uv, vv = u * u, u * v, v * v
        X += T[0, 3] * uu + T[0, 4] * uv + T[0, 5] * vv + T[0, 6] * uu * u + T[0, 7] * uu * v + T[0, 8] * u * vv + T[0, 9] * vv * v
        Y += T[1, 3] * uu + T[1, 4] * uv + T[1, 5] * vv + T[1, 6] * uu * u + T[1, 7] * uu * v + T[1, 8] * u * vv + T[1, 9] * vv * v
    return X / d, Y / d


@njit(**SEQ)
def apply_points(T, norm, pts):
    out = np.empty_like(pts)
    for i in range(len(pts)):
        out[i, 0], out[i, 1] = _apply(T, norm, pts[i, 0], pts[i, 1])
    return out


@njit(**FAST)
def warp_lanczos(src, T, norm, H, W, clamp):
    """Rééchantillonnage Lanczos-3 avec anti-rebond ; NaN hors de la source."""
    C, h, w = src.shape
    out = np.empty((C, H, W), np.float32)
    NL = 1024
    lut = np.zeros(3 * NL + 2)
    for i in range(3 * NL):
        t = i / NL * math.pi
        lut[i] = 1.0 if i == 0 else 3 * math.sin(t) * math.sin(t / 3) / (t * t)
    for y in prange(H):
        kx, ky = np.empty(6), np.empty(6)
        kp, kn = np.empty(6), np.empty(6)
        for x in range(W):
            sx, sy = _apply(T, norm, float(x), float(y))
            # Un pixel sans les 6x6 voisins complets est replié en miroir sur ≤ 0,5 px
            if not (sx >= -0.5 and sy >= -0.5 and sx <= w - 0.5 and sy <= h - 0.5):
                for c in range(C):
                    out[c, y, x] = np.nan
                continue
            ix, iy = int(math.floor(sx)), int(math.floor(sy))
            fx, fy = sx - ix, sy - iy
            for i in range(6):
                kx[i] = lut[int(abs(i - 2 - fx) * NL + 0.5)]
                ky[i] = lut[int(abs(i - 2 - fy) * NL + 0.5)]
            inside = 2 <= ix < w - 3 and 2 <= iy < h - 3
            for i in range(6):
                kp[i], kn[i] = max(kx[i], 0.0), min(kx[i], 0.0)
            tp, tn = kp.sum(), kn.sum()
            wp, wn = 0.0, 0.0
            for j in range(6):
                wp += ky[j] * (tp if ky[j] > 0 else tn)
                wn -= ky[j] * (tn if ky[j] > 0 else tp)
            for c in range(C):
                sp, sn = 0.0, 0.0            # lobes positifs et négatifs séparés
                for j in range(6):
                    yy = iy + j - 2
                    rp, rn = 0.0, 0.0
                    if inside:
                        for i in range(6):
                            v = src[c, yy, ix + i - 2]
                            rp += kp[i] * v
                            rn += kn[i] * v
                    else:
                        yy = -yy if yy < 0 else (2 * h - 2 - yy if yy >= h else yy)
                        for i in range(6):
                            xx = ix + i - 2
                            xx = -xx if xx < 0 else (2 * w - 2 - xx if xx >= w else xx)
                            v = src[c, yy, xx]
                            rp += kp[i] * v
                            rn += kn[i] * v
                    if ky[j] > 0:
                        sp += ky[j] * rp
                        sn -= ky[j] * rn
                    else:
                        sp += ky[j] * rn
                        sn -= ky[j] * rp
                v = (sp - sn) / (wp - wn)
                if clamp > 0 and sn > clamp * sp:
                    # Fort contraste : pas d'anneau plus sombre que le voisinage.
                    # (Supprimer les lobes négatifs, solution courante, fausse de
                    # plusieurs % le flux des étoiles.)
                    lo = np.inf
                    for j in range(1, 5):
                        yy = min(max(iy + j - 2, 0), h - 1)
                        for i in range(1, 5):
                            lo = min(lo, src[c, yy, min(max(ix + i - 2, 0), w - 1)])
                    v = max(v, lo)
                out[c, y, x] = v
    return out


@njit(**PAR)
def drizzle_add(acc, wgt, src, cfa, Tf, normf, Tb, normb, scale, pixfrac,
                gain, offset, weight, reject, nb):
    """Ajoute une brute au drizzle (dépôt surfacique exact de carrés alignés).

    cfa (2x2) >= 0 : src[0] est la mosaïque brute et chaque pixel n'alimente que
    son canal (« Bayer drizzle ») ; cfa[0,0] < 0 : tous les canaux sont déposés.
    Tf : source -> référence ; Tb : référence -> source. offset : grille locale
    (C, ny, nx). reject : carte (H, W) de rejet dans le repère de référence.
    nb : nombre de bandes ; chaque bande de lignes de sortie n'est écrite que par un seul thread.
    """
    C, H, W = acc.shape
    ns, h, w = src.shape
    rh, rw = reject.shape
    ny, nx = offset.shape[1:]
    half = 0.5 * pixfrac * scale
    for b in prange(nb):
        o0, o1 = b * H // nb, (b + 1) * H // nb
        if o1 <= o0:
            continue
        lo, hi = 1e30, -1e30
        for i in range(33):
            for yy in (o0 / scale - 2, o1 / scale + 2):
                _, sy = _apply(Tb, normb, i / 32 * (W / scale), yy)
                lo, hi = min(lo, sy), max(hi, sy)
        for y in range(max(0, int(lo) - 3), min(h, int(hi) + 4)):
            for x in range(w):
                rx, ry = _apply(Tf, normf, float(x), float(y))
                px, py = (rx + 0.5) * scale, (ry + 0.5) * scale
                xa, xb, ya, yb = px - half, px + half, py - half, py + half
                if yb <= o0 or ya >= o1 or xb <= 0 or xa >= W:
                    continue
                qx, qy = min(max(int(rx + 0.5), 0), rw - 1), min(max(int(ry + 0.5), 0), rh - 1)
                if reject[qy, qx]:
                    continue
                gx = min(max((rx + 0.5) * nx / rw - 0.5, 0.0), nx - 1.0)
                gy = min(max((ry + 0.5) * ny / rh - 0.5, 0.0), ny - 1.0)
                mx, my = min(int(gx), max(nx - 2, 0)), min(int(gy), max(ny - 2, 0))
                mx1, my1 = min(mx + 1, nx - 1), min(my + 1, ny - 1)
                fx, fy = gx - mx, gy - my
                one = cfa[0, 0] >= 0
                c0 = cfa[y & 1, x & 1] if one else 0
                c1 = c0 + 1 if one else C
                for c in range(c0, c1):
                    v = src[0 if one else c, y, x]
                    if math.isnan(v):
                        continue
                    o = (1 - fy) * ((1 - fx) * offset[c, my, mx] + fx * offset[c, my, mx1]) + \
                        fy * ((1 - fx) * offset[c, my1, mx] + fx * offset[c, my1, mx1])
                    v = v * gain[c] + o
                    for oy in range(max(o0, int(math.floor(ya))), min(o1, int(math.ceil(yb)))):
                        dy = min(yb, oy + 1.0) - max(ya, float(oy))
                        for ox in range(max(0, int(math.floor(xa))), min(W, int(math.ceil(xb)))):
                            a = dy * (min(xb, ox + 1.0) - max(xa, float(ox))) * weight[c]
                            if a > 0:
                                acc[c, oy, ox] += a * v
                                wgt[c, oy, ox] += a


# ─────────────────────── Intégration ───────────────────────

REJ = {"none": 0, "percentile": 1, "sigma": 2, "winsorized": 3, "linearfit": 4, "esd": 5, "minmax": 6}


@njit(**SEQ)
def _meanstd(a, n):
    m = 0.0
    for i in range(n):
        m += a[i]
    m /= n
    s = 0.0
    for i in range(n):
        s += (a[i] - m) ** 2
    return m, math.sqrt(s / max(n - 1, 1))


@njit(**SEQ)
def _bounds(v, n, method, kl, kh, tmp, crit):
    """Bornes [lo, hi] conservées pour les n valeurs triées v."""
    a, b = 0, n               # intervalle trié conservé : v[a:b]
    if method == 1:           # écrêtage par percentile, relatif à la médiane
        med = _median_sorted(v, n)
        ref = abs(med)
        while a < b and v[a] < med - kl * ref:
            a += 1
        while b > a and v[b - 1] > med + kh * ref:
            b -= 1
    elif method == 6:
        if n > 2:
            a, b = 1, n - 1
    elif method == 2:         # sigma-clipping itératif autour de la médiane
        while b - a > 3:
            k = b - a
            med = _median_sorted(v[a:b], k)
            _, sd = _meanstd(v[a:b], k)
            a0, b0 = a, b
            while b - a > 3 and v[a] < med - kl * sd:
                a += 1
            while b - a > 3 and v[b - 1] > med + kh * sd:
                b -= 1
            if a == a0 and b == b0:
                break
    elif method == 3:         # sigma winsorisé (écart-type robuste de Huber)
        while b - a > 3:
            k = b - a
            med = _median_sorted(v[a:b], k)
            for i in range(k):
                tmp[i] = v[a + i]
            _, sd = _meanstd(tmp, k)
            for _ in range(30):
                lo, hi = med - 1.5 * sd, med + 1.5 * sd
                for i in range(k):
                    tmp[i] = min(max(tmp[i], lo), hi)
                s0 = sd
                _, sd = _meanstd(tmp, k)
                sd *= 1.134
                if abs(sd - s0) <= 5e-3 * s0:
                    break
            a0, b0 = a, b
            while b - a > 3 and v[a] < med - kl * sd:
                a += 1
            while b - a > 3 and v[b - 1] > med + kh * sd:
                b -= 1
            if a == a0 and b == b0:
                break
    elif method == 4:         # écart à la droite ajustée sur les valeurs triées
        while b - a > 4:
            k = b - a
            my = 0.0
            for i in range(a, b):
                my += v[i]
            my /= k
            mx = 0.5 * (k - 1)
            sxy, sxx = 0.0, 0.0
            for i in range(k):
                sxy += (i - mx) * (v[a + i] - my)
                sxx += (i - mx) ** 2
            sl = sxy / sxx
            dev = 0.0
            for i in range(k):
                dev += abs(v[a + i] - my - sl * (i - mx))
            dev /= k
            a0, b0 = a, b
            for i in range(k):
                if a < b0 and v[a0 + i] - my - sl * (i - mx) < -kl * dev and a == a0 + i:
                    a += 1
                else:
                    break
            for i in range(k - 1, -1, -1):
                if v[a0 + i] - my - sl * (i - mx) > kh * dev and b == a0 + i + 1 and b > a:
                    b -= 1
                else:
                    break
            if (a == a0 and b == b0) or b - a < 3:
                if b - a < 3:
                    a, b = a0, b0
                break
    elif method == 5:         # ESD généralisé (Rosner), au plus 30 % de rejets
        kmax = min(int(0.3 * n), len(crit))
        nrej, ra, rb = 0, 0, n
        c = _median_sorted(v, n)        # recentrage : précision des sommes de carrés
        s1, s2 = 0.0, 0.0
        for i in range(n):
            s1 += v[i] - c
            s2 += (v[i] - c) ** 2
        for i in range(kmax):
            k = b - a
            if k < 4:
                break
            m = s1 / k
            var = (s2 - k * m * m) / (k - 1)
            if var <= 0:
                break
            sd = math.sqrt(var)
            dl, dh = m - (v[a] - c), v[b - 1] - c - m
            if dh >= dl:
                R = dh / sd
                b -= 1
                q = v[b] - c
            else:
                R = dl / sd
                q = v[a] - c
                a += 1
            s1 -= q
            s2 -= q * q
            if R > crit[i]:
                nrej, ra, rb = i + 1, a, b
        a, b = ra, rb
    if b <= a:
        a, b = 0, n
    return v[a], v[b - 1]


@njit(**PAR)
def integrate_tile(tile, weights, method, kl, kh, crits, median, rejmask):
    """Combine tile (N, R, W) -> image, carte de rejet basse/haute, poids total.

    crits[n] : valeurs critiques ESD pour n échantillons. rejmask (N, R, W) uint8
    est marqué à 1 pour chaque échantillon rejeté (taille nulle = désactivé).
    """
    N, R, W = tile.shape
    out = np.empty((R, W), np.float32)
    low = np.zeros((R, W), np.uint16)
    high = np.zeros((R, W), np.uint16)
    cov = np.zeros((R, W), np.float32)
    keep = rejmask.shape[0] == N
    for y in prange(R):
        v = np.empty(N)
        tmp = np.empty(N)
        # Recopie en (W, N) : accès mémoire contigus par pixel
        rows = np.empty((W, N), np.float32)
        for i in range(N):
            for x in range(W):
                rows[x, i] = tile[i, y, x]
        for x in range(W):
            n = 0
            for i in range(N):
                q = rows[x, i]
                if not math.isnan(q):
                    v[n] = q
                    n += 1
            if n == 0:
                out[y, x] = np.nan
                continue
            _sort(v, n)
            lo, hi = v[0], v[n - 1]
            if method and n >= 3:
                lo, hi = _bounds(v, n, method, kl, kh, tmp, crits[n])
            s, sw = 0.0, 0.0
            nl, nh = 0, 0
            for i in range(N):
                q = rows[x, i]
                if math.isnan(q):
                    continue
                if q < lo:
                    nl += 1
                elif q > hi:
                    nh += 1
                else:
                    s += weights[i] * q
                    sw += weights[i]
                    continue
                if keep:
                    rejmask[i, y, x] = 1
            low[y, x], high[y, x] = nl, nh
            cov[y, x] = sw
            if median:
                out[y, x] = _median_sorted(v[nl:n - nh], n - nl - nh)
            else:
                out[y, x] = s / sw if sw > 0 else np.nan
    return out, low, high, cov


# ─────────────────────── Traitement ────────────────────────

@njit(**PAR)
def nlm(img, sigma, strength, search, patch):
    """Moyennes non locales ; sigma : carte de bruit local (h, w)."""
    h, w = img.shape
    out = np.empty((h, w), np.float32)
    area = (2 * patch + 1) ** 2
    pad = search + patch
    P = np.empty((h + 2 * pad, w + 2 * pad), np.float32)
    for y in prange(h + 2 * pad):
        yy = y - pad
        yy = abs(yy) if yy < h else 2 * h - 2 - yy
        for x in range(w + 2 * pad):
            xx = x - pad
            xx = abs(xx) if xx < w else 2 * w - 2 - xx
            P[y, x] = img[yy, xx]
    # Bandes : sommes glissantes des différences au carré, par décalage
    band = 24
    for b in prange((h + band - 1) // band):
        y0, y1 = b * band, min(h, (b + 1) * band)
        num = np.zeros((y1 - y0, w))
        den = np.zeros((y1 - y0, w))
        wmax = np.zeros((y1 - y0, w))
        col = np.empty(w + 2 * patch)
        for dy in range(-search, search + 1):
            for dx in range(-search, search + 1):
                if dy == 0 and dx == 0:
                    continue
                for x in range(w + 2 * patch):
                    s = 0.0
                    for k in range(-patch, patch + 1):
                        d = P[y0 + pad + k, x + search] - P[y0 + pad + k + dy, x + search + dx]
                        s += d * d
                    col[x] = s
                for y in range(y0, y1):
                    if y > y0:
                        ya, yb = y + pad + patch, y + pad - patch - 1
                        for x in range(w + 2 * patch):
                            d = P[ya, x + search] - P[ya + dy, x + search + dx]
                            e = P[yb, x + search] - P[yb + dy, x + search + dx]
                            col[x] += d * d - e * e
                    s = 0.0
                    for x in range(2 * patch):
                        s += col[x]
                    for x in range(w):
                        s += col[x + 2 * patch]
                        sg = sigma[y, x]
                        d2 = s / area - 2 * sg * sg
                        s -= col[x]
                        hh = strength * sg
                        c = math.exp(-max(d2, 0.0) / (hh * hh + 1e-20))
                        num[y - y0, x] += c * P[y + pad + dy, x + pad + dx]
                        den[y - y0, x] += c
                        if c > wmax[y - y0, x]:
                            wmax[y - y0, x] = c
        for y in range(y0, y1):
            for x in range(w):
                c = max(wmax[y - y0, x], 1e-6)
                out[y, x] = (num[y - y0, x] + c * img[y, x]) / (den[y - y0, x] + c)
    return out


@njit(**PAR)
def clahe(img, radius, limit, bins):
    """Égalisation locale d'histogramme à contraste limité (tuiles interpolées)."""
    h, w = img.shape
    ny, nx = max(2, int(round(h / (2 * radius)))), max(2, int(round(w / (2 * radius))))
    lut = np.empty((ny, nx, bins + 1))
    for j in prange(ny):
        for i in range(nx):
            H = np.zeros(bins)
            y0, y1, x0, x1 = j * h // ny, (j + 1) * h // ny, i * w // nx, (i + 1) * w // nx
            for y in range(y0, y1):
                for x in range(x0, x1):
                    H[min(max(int(img[y, x] * bins), 0), bins - 1)] += 1
            n = max(1, (y1 - y0) * (x1 - x0))
            cap = limit * n / bins
            ex = 0.0
            for k in range(bins):
                if H[k] > cap:
                    ex += H[k] - cap
                    H[k] = cap
            c = 0.0
            lut[j, i, 0] = 0.0
            for k in range(bins):
                c += (H[k] + ex / bins) / n
                lut[j, i, k + 1] = c
    out = np.empty((h, w), np.float32)
    for y in prange(h):
        gy = min(max((y + 0.5) * ny / h - 0.5, 0.0), ny - 1.0)
        j = min(int(gy), ny - 2)
        fy = gy - j
        for x in range(w):
            gx = min(max((x + 0.5) * nx / w - 0.5, 0.0), nx - 1.0)
            i = min(int(gx), nx - 2)
            fx = gx - i
            p = min(max(img[y, x], 0.0), 1.0) * bins
            k = min(int(p), bins - 1)
            f = p - k
            s = 0.0
            for (jj, ii, ww) in ((j, i, (1 - fy) * (1 - fx)), (j, i + 1, (1 - fy) * fx),
                                 (j + 1, i, fy * (1 - fx)), (j + 1, i + 1, fy * fx)):
                s += ww * (lut[jj, ii, k] * (1 - f) + lut[jj, ii, k + 1] * f)
            out[y, x] = s
    return out
