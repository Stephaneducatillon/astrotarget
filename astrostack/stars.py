"""Détection et mesure des étoiles (centroïde, flux, FWHM, élongation)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import kernels as K


def gauss_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(np.ceil(3.5 * sigma)))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def luminance(data: np.ndarray) -> np.ndarray:
    return data[0] if data.shape[0] == 1 else data.mean(0, dtype=np.float32)


def fill_mesh(m: np.ndarray) -> np.ndarray:
    """Remplace les cellules vides d'une grille par leur plus proche voisine."""
    bad = ~np.isfinite(m)
    if not bad.any():
        return m
    if bad.all():
        return np.zeros_like(m)
    from scipy.ndimage import distance_transform_edt
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return m[tuple(idx)]


def background(plane: np.ndarray, box: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """(grille de fond, grille de bruit), lissées par une médiane 3x3."""
    from scipy.ndimage import median_filter
    bg, rms = K.mesh_background(plane, box)
    return median_filter(fill_mesh(bg), 3, mode="nearest"), median_filter(fill_mesh(rms), 3, mode="nearest")


def noise(plane: np.ndarray) -> float:
    """Écart-type du bruit de fond, insensible au signal étendu et aux étoiles."""
    # Différences de second ordre entre pixels de même couleur : annulent les gradients
    p = plane[:: max(1, plane.size // 400_000) | 1]        # pas impair : alterne les lignes de Bayer
    d = (p[:, 4:] - 2 * p[:, 2:-2] + p[:, :-4]).ravel()
    d = d[np.isfinite(d)]
    if d.size < 10:
        return 0.0
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(6))


@dataclass
class Stars:
    x: np.ndarray
    y: np.ndarray
    amp: np.ndarray
    flux: np.ndarray
    fwhm_max: np.ndarray
    fwhm_min: np.ndarray
    angle: np.ndarray

    def __len__(self):
        return len(self.x)

    @property
    def xy(self):
        return np.column_stack([self.x, self.y])

    @property
    def fwhm(self) -> float:
        return float(np.median(np.sqrt(self.fwhm_max * self.fwhm_min))) if len(self) else float("nan")

    @property
    def roundness(self) -> float:
        return float(np.median(self.fwhm_min / self.fwhm_max)) if len(self) else float("nan")

    def take(self, idx):
        return Stars(*(getattr(self, f)[idx] for f in self.__dataclass_fields__))


def detect(plane: np.ndarray, nsigma: float = 5.0, limit: int = 2000, saturation: float = 0.9) -> Stars:
    """Étoiles triées par flux décroissant.

    Les étoiles saturées servent de repli à l'alignement : elles sont gardées mais
    placées en fin de liste, car leur profil et leur flux sont faux.
    """
    h, w = plane.shape
    plane = np.nan_to_num(plane) if not np.isfinite(plane).all() else plane
    bg, _ = background(plane, 64)
    sub = plane - K.upsample_mesh(bg, h, w)
    conv = K.convolve_sep(sub, gauss_kernel(1.5))
    _, rms = K.mesh_background(conv, 64)
    rms = fill_mesh(rms)
    # Une nébuleuse élève localement le bruit apparent ; on borne sa contribution
    floor = np.median(rms)
    thr = K.upsample_mesh(np.clip(rms, 0.5 * floor, 3 * floor), h, w) * nsigma + 1e-9
    ys, xs = np.nonzero(K.find_peaks(conv, thr, 6))
    empty = Stars(*(np.empty(0) for _ in range(7)))
    if not len(ys):
        return empty
    order = np.argsort(conv[ys, xs])[::-1][: 2 * limit]
    ys, xs = ys[order], xs[order]

    # Rayon d'ajustement adapté à la FWHM, estimée d'abord sur un échantillon
    r = 8
    for _ in range(3):
        s = K.fit_stars(sub, ys[:300], xs[:300], r)
        ok = (s[:, 7] > 0) & (s[:, 7] < 0.2)
        if ok.sum() < 5:
            break
        want = int(np.clip(np.ceil(1.6 * np.median(s[ok, 4])), 4, 24))
        if want == r:
            break
        r = want
    s = K.fit_stars(sub, ys, xs, r)
    ok = (s[:, 7] > 0) & (s[:, 7] < 0.25) & (s[:, 5] > 0.7) & (s[:, 4] < 3 * r) & (s[:, 5] > 0.25 * s[:, 4])
    s = s[ok]
    if not len(s):
        return empty
    peak = plane[np.clip(np.rint(s[:, 1]).astype(int), 0, h - 1), np.clip(np.rint(s[:, 0]).astype(int), 0, w - 1)]
    sat = peak >= saturation
    # Écarte les objets non stellaires (noyaux de galaxies, pixels chauds résiduels)
    fw = np.sqrt(s[:, 4] * s[:, 5])
    med = np.median(fw[~sat]) if (~sat).any() else np.median(fw)
    mad = 1.4826 * np.median(np.abs(fw - med)) + 0.05 * med
    good = (np.abs(fw - med) < 4 * mad) | sat
    s, sat = s[good], sat[good]
    s = s[np.lexsort((-s[:, 3], sat))]
    # Doublons : deux maxima convergeant vers la même étoile
    from scipy.spatial import cKDTree
    drop = {j for _, j in cKDTree(s[:, :2]).query_pairs(1.5)} if len(s) > 1 else set()
    s = np.delete(s, sorted(drop), 0)[:limit]
    return Stars(s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5], s[:, 6])
