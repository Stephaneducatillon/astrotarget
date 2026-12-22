"""Intégration de piles d'images par tuiles (la pile peut dépasser la mémoire)."""
from __future__ import annotations

import numpy as np
from scipy.stats import t as student

from . import kernels as K

METHODS = {"auto": "Automatique", "winsorized": "Sigma winsorisé", "sigma": "Sigma-clipping", "linearfit": "Ajustement linéaire",
           "esd": "ESD généralisé", "percentile": "Percentile", "minmax": "Min / max", "none": "Aucun"}
DEFAULT_KAPPA = {"winsorized": (4.0, 3.0), "sigma": (4.0, 3.0), "linearfit": (5.0, 4.0), "percentile": (0.2, 0.1)}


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
    """Combine une liste de plans 2D (tableaux ou memmaps float).

    reject : liste facultative de tableaux uint8 (H, W) où marquer les rejets.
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
