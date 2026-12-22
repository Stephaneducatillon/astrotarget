"""Intégration de piles d'images par tuiles (la pile peut dépasser la mémoire)."""
from __future__ import annotations

import numpy as np
from scipy.stats import t as student

from . import kernels as K

METHODS = {"auto": "Automatique", "winsorized": "Sigma winsorisé", "sigma": "Sigma-clipping", "linearfit": "Ajustement linéaire",
           "esd": "ESD généralisé", "percentile": "Percentile", "minmax": "Min / max", "none": "Aucun"}
DEFAULT_KAPPA = {"winsorized": (4.0, 3.0), "sigma": (4.0, 3.0), "linearfit": (5.0, 4.0), "percentile": (0.2, 0.1)}


class DiskStack:
    """Tableau (C, H, W) sur disque, lu et écrit par bandes de lignes.

    Des lectures ordinaires plutôt qu'un memmap : Windows refuse d'effacer un
    fichier encore projeté en mémoire, et les temporaires pèsent des dizaines de Go.
    """

    def __init__(self, path, dtype, shape, zero=False):
        self.path, self.dtype, self.shape = path, np.dtype(dtype), tuple(shape)
        with open(path, "wb") as f:
            if zero:
                f.truncate(int(np.prod(self.shape)) * self.dtype.itemsize)

    def write(self, data):
        np.ascontiguousarray(data, self.dtype).tofile(self.path)

    def plane(self, c=0):
        return DiskPlane(self, c)


class DiskPlane:
    def __init__(self, stack, c):
        self.s, self.c, self.shape = stack, c, stack.shape[1:]

    def _span(self, rows):
        H, W = self.shape
        y0, y1, _ = rows.indices(H)
        return y0, y1, (self.c * H + y0) * W * self.s.dtype.itemsize

    def __getitem__(self, rows):
        y0, y1, off = self._span(rows)
        W = self.shape[1]
        return np.fromfile(self.s.path, self.s.dtype, (y1 - y0) * W, offset=off).reshape(y1 - y0, W)

    def __setitem__(self, rows, data):
        _, _, off = self._span(rows)
        with open(self.s.path, "r+b") as f:
            f.seek(off)
            f.write(np.ascontiguousarray(data, self.s.dtype).tobytes())


def auto_method(n: int) -> str:
    return "none" if n < 3 else "winsorized" if n < 20 else "esd"


def available_memory() -> int:
    import psutil
    return psutil.virtual_memory().available


def esd_table(n: int, alpha: float = 0.05) -> np.ndarray:
    """table[m, i] : valeur critique de Rosner du (i+1)-ième rejet pour m images."""
    out = np.full((n + 1, max(1, int(0.3 * n))), np.inf)
    for m in range(4, n + 1):
        i = np.arange(1, int(0.3 * m) + 1)
        i = i[m - i - 1 > 0]
        t = student.ppf(1 - alpha / (2 * (m - i + 1)), m - i - 1)
        out[m, : len(i)] = (m - i) * t / np.sqrt((m - i - 1 + t * t) * (m - i + 1))
    return out


def integrate(planes, weights, method="auto", kappa=None, median=False, reject=None, progress=None):
    """Combine une liste de plans 2D (tableaux ou DiskPlane).

    reject : liste facultative de plans uint8 (H, W) où marquer les rejets.
    Retourne image, fraction rejetée basse, haute, couverture (somme des poids).
    """
    N = len(planes)
    H, W = planes[0].shape
    name = auto_method(N) if method == "auto" else method
    kl, kh = kappa if kappa else DEFAULT_KAPPA.get(name, (4.0, 3.0))
    crits = esd_table(N) if name == "esd" else np.full((N + 1, 1), np.inf)
    out = np.empty((H, W), np.float32)
    low, high = np.empty((H, W), np.uint16), np.empty((H, W), np.uint16)
    cov = np.empty((H, W), np.float32)
    budget = min(0.35 * available_memory(), 3e9)
    rows = int(np.clip(budget / (N * W * 5), 16, H))
    w = np.asarray(weights, float)
    for y in range(0, H, rows):
        y1 = min(H, y + rows)
        tile = np.empty((N, y1 - y, W), np.float32)
        for i, p in enumerate(planes):
            tile[i] = p[y:y1]
        mask = np.zeros(tile.shape if reject is not None else (0, 1, 1), np.uint8)
        out[y:y1], low[y:y1], high[y:y1], cov[y:y1] = K.integrate_tile(
            tile, w, K.REJ[name], kl, kh, crits, median, mask)
        if reject is not None:
            for i, r in enumerate(reject):
                r[y:y1] |= mask[i]
        if progress:
            progress(y1 / H)
    return out, low / N, high / N, cov, name
