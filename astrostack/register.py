"""Appariement d'étoiles et transformations géométriques.

Triangles invariants par rotation/échelle -> similitude par vote -> appariement de
tout le champ -> homographie ou polynôme de degré 3, avec écrêtage des résidus.
Fonctionne quels que soient la rotation (retournement au méridien) et le décalage.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from . import kernels as K


class RegistrationError(Exception):
    pass


@dataclass
class Transform:
    to_src: np.ndarray        # référence -> brute (utilisée pour rééchantillonner)
    norm_ref: np.ndarray
    to_ref: np.ndarray        # brute -> référence (utilisée par le drizzle)
    norm_src: np.ndarray
    matched: int = 0
    rms: float = 0.0          # px
    rotation: float = 0.0     # degrés
    shift: tuple = (0.0, 0.0)

    def ref_to_src(self, pts):
        return K.apply_points(self.to_src, self.norm_ref, np.ascontiguousarray(pts, float))

    def src_to_ref(self, pts):
        return K.apply_points(self.to_ref, self.norm_src, np.ascontiguousarray(pts, float))


def _norm(shape):
    h, w = shape
    return np.array([(w - 1) / 2, (h - 1) / 2, 2.0 / max(h, w)])


def identity(shape) -> Transform:
    n = _norm(shape)
    T = np.zeros((3, 10))
    T[0, 0], T[0, 1], T[1, 0], T[1, 2], T[2, 0] = n[0], 1 / n[2], n[1], 1 / n[2], 1
    return Transform(T, n, T.copy(), n)


def _triangles(xy, bright, neigh):
    """Triangles : toutes les combinaisons des étoiles brillantes + voisinages."""
    n = len(xy)
    tri = set(combinations(range(min(n, bright)), 3))
    if n > 3:
        _, nb = cKDTree(xy).query(xy, k=min(neigh + 1, n))
        for row in nb:
            for c in combinations(sorted(row.tolist()), 3):
                tri.add(c)
    t = np.array(sorted(tri), int)
    p = xy[t]
    # côté i = opposé au sommet i ; on trie les sommets par côté opposé
    side = np.stack([np.hypot(*(p[:, (i + 1) % 3] - p[:, (i + 2) % 3]).T) for i in range(3)], 1)
    o = np.argsort(side, 1)
    t, side = np.take_along_axis(t, o, 1), np.take_along_axis(side, o, 1)
    inv = np.column_stack([side[:, 0] / side[:, 2], side[:, 1] / side[:, 2]])
    # Triangles quasi isocèles, plats ou minuscules : ordre des sommets ambigu
    ok = (side[:, 2] > 20) & (inv[:, 0] > 0.15) & (inv[:, 1] < 0.985) & (inv[:, 1] - inv[:, 0] > 0.015) \
        & (inv.sum(1) > 1.03)
    return t[ok], inv[ok]


def _similarity(src, ref, tol):
    """Meilleure similitude ref -> src par vote. Retourne (a, b) : s = a·r + b."""
    best, nbest = None, 0
    for nstar, bright, neigh in ((60, 18, 5), (150, 25, 6), (300, 40, 6)):
        rs, ss = ref[:nstar], src[:nstar]
        if len(rs) < 4 or len(ss) < 4:
            break
        tr, ir = _triangles(rs, bright, neigh)
        ts, is_ = _triangles(ss, bright, neigh)
        if not len(tr) or not len(ts):
            continue
        d, j = cKDTree(is_).query(ir, k=min(3, len(is_)), distance_upper_bound=0.006)
        d, j = d.reshape(len(ir), -1), j.reshape(len(ir), -1)
        r_i, col = np.nonzero(np.isfinite(d))
        if not len(r_i):
            continue
        s_i = j[r_i, col]
        zr = rs[tr[r_i]] @ [1, 1j]
        zs = ss[ts[s_i]] @ [1, 1j]
        dr, ds = zr - zr.mean(1, keepdims=True), zs - zs.mean(1, keepdims=True)
        a = (ds * dr.conj()).sum(1) / (np.abs(dr) ** 2).sum(1)
        b = zs.mean(1) - a * zr.mean(1)
        res = np.abs(ds - a[:, None] * dr).max(1)
        ok = (res < tol) & (np.abs(a) > 0.3) & (np.abs(a) < 3.3)
        a, b = a[ok], b[ok]
        if not len(a):
            continue
        if len(a) > 4000:
            pick = np.argsort(res[ok])[:4000]
            a, b = a[pick], b[pick]
        tree = cKDTree(ss)
        z = rs @ [1, 1j]
        pred = a[:, None] * z[None] + b[:, None]
        dist, idx = tree.query(np.column_stack([pred.real.ravel(), pred.imag.ravel()]), distance_upper_bound=tol)
        hit = np.isfinite(dist).reshape(pred.shape)
        votes = hit.sum(1)
        i = int(votes.argmax())
        distinct = len(np.unique(idx.reshape(pred.shape)[i][hit[i]]))
        if distinct > nbest:
            best, nbest = (a[i], b[i]), distinct
        if nbest >= max(10, 0.3 * min(len(rs), len(ss))):
            break
    if best is None or nbest < 5:
        raise RegistrationError("champ d'étoiles non reconnu")
    return best


def _monomials(q, deg):
    x, y = q.T
    cols = [np.ones_like(x), x, y]
    if deg == 3:
        cols += [x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3]
    return np.stack(cols, 1)


def _fit(p, q, norm, model):
    """Ajuste p -> q. Modèles : similarity, affine, homography, poly3."""
    u = (p - norm[:2]) * norm[2]
    T = np.zeros((3, 10))
    T[2, 0] = 1
    if model == "similarity":
        x, y = u.T
        o, z = np.ones_like(x), np.zeros_like(x)
        A = np.concatenate([np.stack([x, -y, o, z], 1), np.stack([y, x, z, o], 1)])
        a, b, c, d = np.linalg.lstsq(A, np.concatenate([q[:, 0], q[:, 1]]), rcond=None)[0]
        T[0, :3], T[1, :3] = (c, a, -b), (d, b, a)
    elif model in ("affine", "poly3"):
        M = _monomials(u, 3 if model == "poly3" else 1)
        T[:2, :M.shape[1]] = np.linalg.lstsq(M, q, rcond=None)[0].T
        T[2, 3] = float(model == "poly3")
    else:
        c, s = q.mean(0), max(q.std(), 1e-9)      # conditionnement du DLT
        v = (q - c) / s
        M = _monomials(u, 1)
        Z = np.zeros_like(M)
        A = np.concatenate([np.hstack([M, Z, -v[:, :1] * M]), np.hstack([Z, M, -v[:, 1:] * M])])
        H = np.linalg.svd(A, full_matrices=False)[2][-1].reshape(3, 3)
        H /= H[2, 0]
        T[2, :3] = H[2]
        T[0, :3], T[1, :3] = H[0] * s + c[0] * H[2], H[1] * s + c[1] * H[2]
    return T


def register(src_xy, ref_xy, src_shape, ref_shape, model: str = "auto", tol: float = 3.0) -> Transform:
    """Transformation entre deux listes d'étoiles triées par éclat décroissant."""
    if len(src_xy) < 5 or len(ref_xy) < 5:
        raise RegistrationError(f"trop peu d'étoiles ({len(src_xy)})")
    a, b = _similarity(src_xy, ref_xy, tol)
    nr, ns = _norm(ref_shape), _norm(src_shape)
    z = a * (ref_xy @ [1, 1j]) + b
    pred = np.column_stack([z.real, z.imag])
    tree = cKDTree(src_xy)

    def pairs(pred, radius):
        d, j = tree.query(pred, distance_upper_bound=radius)
        i = np.nonzero(np.isfinite(d))[0]
        # Bijection : chaque étoile source garde son plus proche candidat
        i = i[np.argsort(d[i])]
        _, first = np.unique(j[i], return_index=True)
        i = i[first]
        return i, j[i]

    chosen = "similarity"
    for step in range(5):
        i, j = pairs(pred, tol * 2 if step == 0 else tol)
        if len(i) < 5:
            raise RegistrationError("trop peu d'étoiles appariées")
        n = len(i)
        if step == 0:
            chosen = "similarity" if n < 8 else "affine"
        elif model == "auto":
            chosen = "poly3" if n >= 150 else "homography" if n >= 12 else "affine" if n >= 6 else "similarity"
        else:
            need = {"similarity": 3, "affine": 6, "homography": 8, "poly3": 30}[model]
            chosen = model if n >= need else "similarity"
        keep = np.ones(n, bool)
        for _ in range(5):
            T = _fit(ref_xy[i[keep]], src_xy[j[keep]], nr, chosen)
            r = np.hypot(*(K.apply_points(T, nr, ref_xy[i]) - src_xy[j]).T)
            lim = max(3.5 * 1.4826 * np.median(r[keep]), 0.1)
            new = r < lim
            if new.sum() < 5 or (new == keep).all():
                break
            keep = new
        pred = K.apply_points(T, nr, ref_xy)
    i, j = i[keep], j[keep]
    rms = float(np.sqrt(np.mean(r[keep] ** 2)))
    # Coïncidences attendues entre deux champs sans rapport : à dépasser nettement
    chance = len(ref_xy) * len(src_xy) * np.pi * tol ** 2 / (src_shape[0] * src_shape[1])
    if len(i) < max(5, 0.15 * min(len(src_xy), len(ref_xy)), min(3 * chance, 0.5 * len(ref_xy))):
        raise RegistrationError("champ d'étoiles non reconnu")
    if rms > tol / 1.5:
        raise RegistrationError(f"résidus trop élevés ({rms:.2f} px)")
    inv = _fit(src_xy[j], ref_xy[i], ns, chosen)
    c = np.array([[nr[0], nr[1]]])
    return Transform(T, nr, inv, ns, len(i), rms, float(np.degrees(np.angle(a))),
                     tuple((K.apply_points(T, nr, c) - ns[:2])[0]))
