"""Ciel synthétique dont la vérité est connue, avec les défauts d'une vraie séance."""
import numpy as np

from astrostack import io


def render(x, y, flux, fwhm, h, w):
    s = fwhm / 2.3548
    out = np.zeros((h, w))
    R = int(5 * s + 2)
    for xi, yi, f in zip(x, y, flux):
        ix, iy = int(round(xi)), int(round(yi))
        x0, x1, y0, y1 = max(0, ix - R), min(w, ix + R + 1), max(0, iy - R), min(h, iy + R + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        gx = np.exp(-0.5 * ((np.arange(x0, x1) - xi) / s) ** 2)
        gy = np.exp(-0.5 * ((np.arange(y0, y1) - yi) / s) ** 2)
        out[y0:y1, x0:x1] += f / (2 * np.pi * s * s) * gy[:, None] * gx
    return out


class Sky:
    """Champ d'étoiles + nébuleuse, observé en couleur (Bayer RGGB) ou en mono."""

    def __init__(self, h=400, w=600, n=220, seed=1, nebula=0.01, color=True):
        r = np.random.default_rng(seed)
        self.h, self.w = h, w
        self.x, self.y = r.uniform(-60, w + 60, n), r.uniform(-60, h + 60, n)
        self.flux = np.clip(0.15 * r.pareto(1.1, n) + 0.12, 0, 6)
        t = r.uniform(0.7, 1.3, n)
        self.rgb = np.stack([t, np.ones(n), 2 - t]) if color else np.ones((1, n))
        self.nebula = nebula

    def scene(self, angle=0.0, dx=0.0, dy=0.0, fwhm=2.8):
        """Image sans bruit (C, H, W) ; la rotation se fait autour du centre."""
        cx, cy = (self.w - 1) / 2, (self.h - 1) / 2
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        X, Y = self.x - cx, self.y - cy
        x, y = c * X - s * Y + cx + dx, s * X + c * Y + cy + dy
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        u, v = xx - cx - dx, yy - cy - dy
        u, v = c * u + s * v, -s * u + c * v
        neb = self.nebula * np.exp(-((u / 70) ** 2 + (v / 45) ** 2))
        tint = (1.5, 0.7, 0.8) if len(self.rgb) == 3 else (1,)
        return np.stack([render(x, y, self.flux * k, fwhm, self.h, self.w) + neb * t for k, t in zip(self.rgb, tint)])


BIAS, EXP = 0.01, 120.0


class Camera:
    def __init__(self, sky, seed=2, read=3e-4, full=20000):
        r = self.r = np.random.default_rng(seed)
        self.sky, self.read, self.full = sky, read, full
        shp = sky.h, sky.w
        self.dark = np.full(shp, 0.002)
        self.hot = r.random(shp) < 0.001
        self.dark[self.hot] += r.uniform(0.02, 0.4, self.hot.sum())
        yy, xx = np.mgrid[0:shp[0], 0:shp[1]]
        rr = ((xx - shp[1] / 2) ** 2 + (yy - shp[0] / 2) ** 2) / (shp[1] / 2) ** 2
        self.flat = (1 - 0.35 * rr / rr.max()) * r.normal(1, 0.01, shp)
        self.color = len(sky.rgb) == 3

    def expose(self, electrons_frac, dark=True):
        sig = np.maximum(electrons_frac + (self.dark if dark else 0), 0)
        a = self.r.poisson(sig * self.full) / self.full + BIAS + self.r.normal(0, self.read, sig.shape)
        return (np.clip(a, 0, 1) * 65535).round().astype(np.uint16)

    def mosaic(self, scene):
        if not self.color:
            return scene[0].copy()
        m = scene[1].copy()
        m[0::2, 0::2], m[1::2, 1::2] = scene[0, 0::2, 0::2], scene[2, 1::2, 1::2]
        return m

    def light(self, sky_level=0.02, transparency=1.0, gradient=0.0, trail=False, **kw):
        s = self.sky.scene(**kw) * transparency
        xx = np.linspace(-0.5, 0.5, self.sky.w)[None]
        s = s + sky_level * (1 + gradient * xx)
        if trail:                       # satellite
            y = (np.arange(self.sky.w) * 0.35 + self.r.uniform(20, 120)).astype(int)
            for k in range(3):
                ok = y + k < self.sky.h
                s[:, (y + k)[ok], np.arange(self.sky.w)[ok]] += 0.1
        return self.expose(self.mosaic(s) * self.flat)


def write(path, a, kind, exp, cfa=True, **extra):
    from astropy.io import fits
    h = fits.PrimaryHDU(a)
    h.header.update({"IMAGETYP": kind, "EXPTIME": exp, "ROWORDER": "TOP-DOWN", **extra})
    if cfa:
        h.header["BAYERPAT"] = "RGGB"
    h.writeto(path, overwrite=True)
    return str(path)


def session(folder, sky, n=12, ncal=10, seed=5, **kw):
    """Écrit une séance complète ; renvoie les listes de fichiers et les poses."""
    folder.mkdir(parents=True, exist_ok=True)
    r, cam = np.random.default_rng(seed), Camera(sky)
    cfa = cam.color
    out = {k: [] for k in ("lights", "bias", "darks", "flats")}
    poses = []
    for i in range(ncal):
        z = np.zeros((sky.h, sky.w))
        out["bias"].append(write(folder / f"bias_{i}.fits", cam.expose(z, False), "Bias", 0.0, cfa))
        out["darks"].append(write(folder / f"dark_{i}.fits", cam.expose(z), "Dark", EXP, cfa))
        out["flats"].append(write(folder / f"flat_{i}.fits", cam.expose(0.5 * cam.flat, False), "Flat", 1.0, cfa))
    for i in range(n):
        pose = dict(angle=0, dx=0, dy=0) if i == 0 else dict(angle=r.uniform(-1.5, 1.5) + (180 if i >= 2 * n // 3 else 0), dx=r.uniform(-9, 9), dy=r.uniform(-9, 9))
        poses.append(pose)
        a = cam.light(trail=i % 3 == 1, transparency=r.uniform(0.8, 1) if i else 1, gradient=r.uniform(0, 0.6) if i else 0, sky_level=r.uniform(0.015, 0.03) if i else 0.02, **pose, **kw)
        out["lights"].append(write(folder / f"light_{i:03}.fits", a, "Light", EXP, cfa))
    return out, poses, cam


def image(data, **meta):
    return io.Image(np.asarray(data, np.float32), {"linear": True, **meta})
