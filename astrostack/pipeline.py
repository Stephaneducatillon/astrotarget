"""Prétraitement complet : maîtres, calibration, alignement, normalisation, empilement."""
from __future__ import annotations

import csv
import shutil
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numba
import numpy as np

from . import io, kernels as K, stars as S
from .integrate import DiskStack, available_memory, integrate
from .register import RegistrationError, Transform, identity, register


class Cancelled(Exception):
    pass


class PipelineError(Exception):
    """Erreur destinée à être montrée telle quelle à l'utilisateur."""


@dataclass
class Settings:
    cfa: str = "auto"                 # auto, none, RGGB, BGGR, GRBG, GBRG
    cosmetic: bool = True
    hot_sigma: float = 6.0
    model: str = "auto"               # auto, similarity, affine, homography, poly3
    normalization: str = "local"      # local, global, none
    weighting: str = "psf"            # psf (bruit + finesse), noise, none
    rejection: str = "auto"
    kappa_low: float = 0.0            # 0 = valeur par défaut de la méthode
    kappa_high: float = 0.0
    combine: str = "mean"             # mean, median
    drizzle: float = 0.0              # 0 = désactivé, sinon échelle (1, 1.5, 2, 3)
    pixfrac: float = 0.9
    filter_sigma: float = 3.0         # exclusion des mauvaises brutes (0 = aucune)
    reference: str = ""               # vide = choix automatique
    compact: bool = False             # cache en float16 (2x moins de disque)
    cache_dir: str = ""


@dataclass
class Frame:
    path: str
    meta: dict = field(default_factory=dict)
    stars: S.Stars | None = None
    count: int = 0
    fwhm: float = float("nan")
    roundness: float = float("nan")
    background: float = float("nan")
    gradient: float = 0.0             # amplitude du fond de ciel, à grande échelle
    noise: list = field(default_factory=list)
    shape: tuple = ()
    transform: Transform | None = None
    gain: list = field(default_factory=list)
    offset: np.ndarray | None = None
    weight: list = field(default_factory=list)
    score: float = 0.0
    status: str = "ok"                # ok, ou la raison de l'exclusion

    def row(self) -> dict:
        t = self.transform
        return {"fichier": Path(self.path).name, "filtre": self.meta.get("filter") or "", "pose_s": self.meta.get("exposure"),
                "etoiles": self.count, "fwhm_px": round(self.fwhm, 2), "rondeur": round(self.roundness, 3),
                "fond": round(self.background, 5), "bruit": round(float(np.mean(self.noise)), 6) if self.noise else None,
                "appariees": t.matched if t else None, "residu_px": round(t.rms, 3) if t else None,
                "rotation_deg": round(t.rotation, 2) if t else None,
                "poids": round(float(np.mean(self.weight)), 3) if self.weight else None, "statut": self.status}


@dataclass
class Result:
    image: io.Image
    name: str
    frames: list[Frame]
    rejection: np.ndarray             # (H, W) fraction d'échantillons rejetés
    coverage: np.ndarray              # (H, W) 0..1


def _prefetch(fn, items, depth=2):
    """Exécute fn en avance dans des threads (E/S), rend les résultats dans l'ordre.

    fn ne doit pas appeler de noyau parallèle : ceux-ci restent sur le thread appelant.
    """
    items = list(items)
    with ThreadPoolExecutor(depth) as ex:
        futs = [ex.submit(fn, it) for it in items[:depth]]
        try:
            for i, it in enumerate(items):
                yield it, futs[i]
                futs[i] = None
                if i + depth < len(items):
                    futs.append(ex.submit(fn, items[i + depth]))
        finally:
            for f in futs:
                if f is not None:
                    f.cancel()


class Pipeline:
    def __init__(self, settings: Settings | None = None, log=print, progress=None):
        self.s = settings or Settings()
        self.log = log
        self._progress = progress or (lambda f, m: None)
        self._span = (0.0, 1.0)
        self._masters: dict = {}
        self._warned: set = set()

    # ── Suivi ──
    def _step(self, a, b):
        self._span = (a, b)

    def progress(self, f, msg=""):
        a, b = self._span
        self._progress(a + (b - a) * f, msg)      # peut lever Cancelled

    def warn(self, msg):
        if msg not in self._warned:
            self._warned.add(msg)
            self.log("⚠ " + msg)

    def _cache(self, need):
        """Dossier temporaire, après vérification de l'espace disponible."""
        base = Path(self.s.cache_dir or tempfile.gettempdir())
        base.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(base).free
        if need > free * 0.95:
            raise PipelineError(f"Espace disque insuffisant dans {base} : {need / 1e9:.1f} Go nécessaires, {free / 1e9:.1f} Go libres. "
                                "Choisissez un autre dossier de travail ou activez le cache compact.")
        return tempfile.TemporaryDirectory(prefix="astrostack_", dir=base, ignore_cleanup_errors=True)

    # ── Images maîtres ──
    def _master(self, paths, kind, prep=None):
        """Empile des images de calibration ; un fichier unique est pris comme maître."""
        paths = sorted(str(p) for p in paths)
        load = lambda p: io.load(p, self.s.cfa)
        first = load(paths[0])
        if len(paths) == 1:
            m = prep(first) if prep else first.data
            self.log(f"Maître {kind} : {Path(paths[0]).name}")
            return m, first.meta
        C, H, W = first.shape
        N = len(paths)
        with self._cache(N * C * H * W * 4) as d:
            mm = []
            for i, (p, fut) in enumerate(_prefetch(load, paths)):
                im = fut.result()
                if im.shape != first.shape:
                    raise PipelineError(f"{Path(p).name} : dimensions {im.shape} différentes des autres images « {kind} » {first.shape}")
                mm.append(DiskStack(Path(d) / f"{i}.raw", np.float32, im.shape))
                mm[i].write(prep(im) if prep else im.data)
                self.progress(0.7 * i / N, f"Maître {kind} : lecture {i + 1}/{N}")
            out = np.stack([integrate([m.plane(c) for m in mm], np.ones(N), "winsorized" if N >= 4 else "none",
                                      median=N == 3, progress=lambda f: self.progress(0.7 + 0.3 * f, f"Maître {kind}"))[0]
                            for c in range(C)])
        self.log(f"Maître {kind} : {N} images combinées")
        return out, first.meta

    def build_masters(self, bias=(), darks=(), flats=(), darkflats=()):
        m = self._masters = {"bias": None, "darks": {}, "flats": {}}
        if bias:
            m["bias"] = self._master(bias, "bias")[0]
        groups = defaultdict(list)
        for p in darks:
            groups[round(io.peek(p).get("exposure") or 0, 3)].append(p)
        for exp, ps in groups.items():
            m["darks"][exp] = self._master(ps, f"dark {exp:g} s")[0]
        fdark = self._master(darkflats, "dark de flat")[0] if darkflats else None
        groups = defaultdict(list)
        for p in flats:
            groups[(io.peek(p).get("filter") or "").strip()].append(p)
        for filt, ps in groups.items():
            def prep(im):
                ped = fdark if fdark is not None else m["bias"]
                if ped is None:
                    ped = im.meta.get("black", 0.0)
                    if not ped:
                        self.warn("Flats sans bias ni dark de flat : la correction du vignettage sera imparfaite.")
                elif ped.shape != im.shape:
                    raise PipelineError("Les flats et leurs bias/darks n'ont pas les mêmes dimensions.")
                a = im.data - ped
                return a / max(float(np.median(a)), 1e-6)
            f, meta = self._master(ps, f"flat {filt}".strip(), prep)
            # Chaque couleur de la mosaïque est normalisée à part : le flat ne
            # corrige que l'éclairement et ne modifie pas la balance des blancs.
            if meta.get("cfa"):
                for y in (0, 1):
                    for x in (0, 1):
                        f[0, y::2, x::2] /= np.median(f[0, y::2, x::2])
            else:
                f /= np.median(f, axis=(1, 2), keepdims=True)
            m["flats"][filt] = f.astype(np.float32)

    # ── Calibration d'une brute ──
    def calibrate(self, img: io.Image) -> np.ndarray:
        m = self._masters or {"bias": None, "darks": {}, "flats": {}}
        d = img.data
        C, H, W = d.shape
        bias, flats, darks = m["bias"], m["flats"], m["darks"]
        exp = img.meta.get("exposure") or 0
        dark, k = None, 1.0
        if darks:
            e = min(darks, key=lambda v: abs(v - exp))
            dark = darks[e]
            if e > 0 and exp > 0 and abs(e - exp) > 0.02 * exp:
                if bias is not None:
                    k = exp / e
                    self.warn(f"Dark de {e:g} s ajusté pour des poses de {exp:g} s.")
                else:
                    self.warn(f"Dark de {e:g} s pour des poses de {exp:g} s, sans bias pour l'ajuster : résultat imparfait.")
        filt = (img.meta.get("filter") or "").strip()
        flat = flats.get(filt)
        if flat is None and flats:
            if len(flats) == 1:
                flat = next(iter(flats.values()))
            else:
                self.warn(f"Aucun flat pour le filtre « {filt or 'sans nom'} ».")
        for what, a in (("bias", bias), ("dark", dark), ("flat", flat)):
            if a is not None and a.shape != d.shape:
                raise PipelineError(f"Le maître {what} {a.shape[1:]} n'a pas les dimensions des brutes {d.shape[1:]}. Vérifiez le binning et la caméra.")
        if bias is None:
            bias = np.zeros_like(d) if dark is not None else np.full_like(d, img.meta.get("black", 0.0))
        one = np.ones_like(d) if flat is None else flat
        if dark is None:
            dark = bias
        cfa = img.meta.get("cfa")
        for c in range(C):
            K.calibrate_plane(d[c], dark[c], one[c], k, bias[c])
            if self.s.cosmetic:
                d[c], n = K.cosmetic(d[c], 2 if cfa else 1, self.s.hot_sigma, self.s.hot_sigma)
        return d

    def _prepare(self, img: io.Image):
        """(image calibrée en couleurs, mosaïque calibrée)."""
        mosaic = self.calibrate(img)
        cfa = img.meta.get("cfa")
        return (K.debayer_edge(mosaic[0], io.cfa_array(cfa)) if cfa else mosaic), mosaic

    # ── Analyse ──
    def analyse(self, paths, keep=None) -> list[Frame]:
        frames = []
        paths = [str(p) for p in paths]
        load = lambda p: io.load(p, self.s.cfa)
        for i, (p, fut) in enumerate(_prefetch(load, paths)):
            self.progress(i / len(paths), f"Analyse {i + 1}/{len(paths)} : {Path(p).name}")
            f = Frame(p)
            frames.append(f)
            try:
                img = fut.result()
            except io.ImageError as e:
                f.status = "illisible"
                self.log(f"✗ {e}")
                continue
            f.meta = img.meta
            rgb, mosaic = self._prepare(img)
            f.shape = rgb.shape
            lum = S.luminance(rgb)
            f.stars = S.detect(lum)
            f.count, f.fwhm, f.roundness = len(f.stars), f.stars.fwhm, f.stars.roundness
            f.background = float(np.median(lum[::7, ::7]))
            g = K.mesh_background(lum, max(96, max(lum.shape) // 8))[0]
            f.gradient = float(np.ptp(g[np.isfinite(g)])) if np.isfinite(g).any() else 0.0
            f.noise = [S.noise(c) for c in rgb]
            if keep is not None:
                keep(i, rgb)
        return frames

    def select(self, frames):
        """Exclut les brutes aberrantes (nuages, bougé, mise au point)."""
        ok = [f for f in frames if f.status == "ok"]
        for f in ok:
            if f.count < 5:
                f.status = "trop peu d'étoiles"
        ok = [f for f in ok if f.status == "ok"]
        k = self.s.filter_sigma
        if k <= 0 or len(ok) < 5:
            return
        # Par filtre : FWHM et nombre d'étoiles en dépendent
        groups = defaultdict(list)
        for f in ok:
            groups[f.meta.get("filter") or ""].append(f)
        for g in groups.values():
            if len(g) < 5:
                continue
            for attr, sign, floor, why in (("fwhm", 1, 0.08, "étoiles trop larges"), ("roundness", -1, 0.05, "étoiles allongées"),
                                           ("count", -1, 0.12, "étoiles manquantes (nuages ?)")):
                v = np.array([getattr(f, attr) for f in g], float)
                med = np.median(v)
                sd = max(1.4826 * np.median(np.abs(v - med)), floor * med)
                for f, x in zip(g, v):
                    if f.status == "ok" and sign * (x - med) > k * sd:
                        f.status = why

    def _pick_reference(self, frames) -> Frame:
        ok = [f for f in frames if f.status == "ok"]
        if not ok:
            raise PipelineError("Aucune brute exploitable : aucune image ne contient assez d'étoiles.")
        if self.s.reference:
            for f in frames:
                if Path(f.path) == Path(self.s.reference):
                    if f.stars is None or f.count < 5:
                        raise PipelineError("L'image de référence choisie ne contient pas assez d'étoiles.")
                    f.status = "ok"
                    return f
            self.warn("La référence choisie n'est pas dans les brutes : choix automatique.")
        fw = np.median([f.fwhm for f in ok])
        cnt = np.median([f.count for f in ok])
        for f in ok:
            f.score = min(f.count / cnt, 1.5) * (fw / f.fwhm) ** 2 * f.roundness
        return max(ok, key=lambda f: f.score)

    # ── Exécution ──
    def run(self, lights, bias=(), darks=(), flats=(), darkflats=()) -> list[Result]:
        """Traite toutes les brutes ; un résultat par filtre, tous alignés entre eux."""
        lights = sorted({str(p) for p in lights})
        if len(lights) < 2:
            raise PipelineError("Il faut au moins deux brutes (lights) à empiler.")
        t0 = time.time()
        self._step(0, 0.1 if (bias or darks or flats or darkflats) else 0.0)
        self.build_masters(bias, darks, flats, darkflats)

        # Brutes calibrées gardées en mémoire si elles tiennent (évite un 2e calcul)
        self._step(self._span[1], 0.45)
        ram, limit = {}, 0.4 * available_memory()

        def keep(i, rgb):
            if (len(ram) + 1) * rgb.nbytes < limit:
                ram[lights[i]] = rgb.copy() if rgb.base is not None else rgb
        frames = self.analyse(lights, None if self.s.drizzle and self.s.cfa != "none" else keep)
        self.select(frames)
        ref = self._pick_reference(frames)
        ref = self._align_centered(frames, ref)
        self.log(f"Référence : {Path(ref.path).name} ({ref.count} étoiles, FWHM {ref.fwhm:.2f} px)")
        groups = defaultdict(list)
        for f in frames:
            if f.status == "ok":
                groups[(f.meta.get("filter") or "").strip()].append(f)
            else:
                ram.pop(f.path, None)
                self.log(f"✗ {Path(f.path).name} exclue : {f.status}")
        if not groups:
            raise PipelineError("Aucune brute n'a pu être alignée.")
        results = []
        for g, (filt, fs) in enumerate(sorted(groups.items())):
            self._step(0.45 + 0.55 * g / len(groups), 0.45 + 0.55 * (g + 1) / len(groups))
            if len(fs) < 2:
                self.log(f"✗ Filtre « {filt} » ignoré : une seule brute utilisable.")
                continue
            allf = [f for f in frames if (f.meta.get("filter") or "").strip() == filt]
            results.append(self._stack(filt, fs, ref, allf, ram))
        if not results:
            raise PipelineError("Aucun filtre n'a au moins deux brutes utilisables.")
        self._step(0, 1)
        self.progress(1.0, "Terminé")
        self.log(f"Terminé en {time.time() - t0:.0f} s")
        return results

    def _align_centered(self, frames, ref) -> Frame:
        """Aligne ; si le champ tourne (monture alt-azimutale), prend pour référence
        une bonne brute au milieu de la rotation : le champ commun est plus grand."""
        before = [f.status for f in frames]
        self._align(frames, ref)
        ok = [f for f in frames if f.status == "ok"]
        if self.s.reference or len(ok) < 3:
            return ref
        # Modulo 180° : un retournement au méridien couvre le même rectangle
        a = np.radians([f.transform.rotation for f in ok]) * 2
        diff = np.abs(np.angle(np.exp(1j * (a[:, None] - a[None])))) / 2
        mean = np.degrees(diff.mean(1))
        i = ok.index(ref)
        good = [j for j, f in enumerate(ok) if f.score >= 0.85 * ref.score]
        j = min(good, key=lambda j: mean[j])
        if mean[i] - mean[j] < 1:
            return ref
        for f, st in zip(frames, before):
            f.status = st
        self._align(frames, ok[j])
        return ok[j]

    def _align(self, frames, ref):
        for f in frames:
            if f.status != "ok":
                continue
            if f.shape[0] != ref.shape[0]:
                f.status = "couleur et mono mélangés"
            elif f is ref:
                f.transform = identity(ref.shape[1:])
                f.transform.matched = ref.count
            else:
                try:
                    f.transform = register(f.stars.xy, ref.stars.xy, f.shape[1:], ref.shape[1:], self.s.model)
                except RegistrationError as e:
                    f.status = f"alignement impossible : {e}"

    def _load_rgb(self, f):
        return io.load(f.path, self.s.cfa)

    def _stack(self, filt, frames, ref, allf, ram) -> Result:
        s = self.s
        C, H, W = ref.shape
        N = len(frames)
        tag = f"[{filt}] " if filt else ""
        # Les fonds sont ramenés à celui de `base` : on prend la brute au ciel le plus
        # plat (le moins de lune et de pollution), pas forcément la plus nette.
        if s.normalization == "local" and not s.reference:
            clear = np.median([f.count for f in frames])
            base = min((f for f in frames if f.count >= 0.8 * clear), key=lambda f: f.gradient)
        else:
            base = ref if ref in frames else min(frames, key=lambda f: f.fwhm / max(f.count, 1) ** 0.5)
        order = [base] + [f for f in frames if f is not base]
        dtype, size = self._plan(N, C, H, W)
        rx = np.ascontiguousarray(ref.stars.x[:800])
        ry = np.ascontiguousarray(ref.stars.y[:800])
        rad = max(2.5, 1.3 * max(f.fwhm for f in frames))
        # Grille de normalisation locale : ~8 cellules sur le grand côté
        box = max(96, max(H, W) // 8)
        kap = (s.kappa_low, s.kappa_high) if s.kappa_low > 0 and s.kappa_high > 0 else None
        acc, wsum = np.zeros((C, H, W)), np.zeros((C, H, W))
        rej, cov = np.zeros((H, W)), np.zeros((H, W))
        with self._cache(min(size, N) * C * H * W * dtype().nbytes + (N * H * W if s.drizzle else 0)) as tmp:
            planes, rejs, start = [], [] if s.drizzle else None, 0
            flux0 = bg0 = None
            todo = [f for f in order if f.path not in ram]
            feed = _prefetch(self._load_rgb, todo)
            span = 0.8 if s.drizzle else 1.0
            for i, f in enumerate(order):
                self.progress(span * 0.75 * i / N + span * 0.25 * start / N, f"{tag}Alignement {i + 1}/{N}")
                if f.path in ram:
                    rgb = ram.pop(f.path)
                else:
                    rgb = self._prepare(next(feed)[1].result())[0]
                t = f.transform
                w = K.warp_lanczos(np.ascontiguousarray(rgb), t.to_src, t.norm_ref, H, W, 0.3)
                del rgb
                flux = [K.aperture_flux(p, rx, ry, rad) for p in w]
                mesh = np.stack([K.mesh_background(p, box)[0] for p in w])
                if i == 0:
                    flux0, bg0 = flux, mesh
                self._normalize(f, flux, flux0, mesh, bg0, w)
                self._weight(f)
                planes.append(DiskStack(Path(tmp) / f"{len(planes)}.raw", dtype, w.shape))
                planes[-1].write(w)
                if rejs is not None:
                    rejs.append(DiskStack(Path(tmp) / f"r{i}.raw", np.uint8, (1, H, W), zero=True).plane())
                if i + 1 < N and (len(planes) < size or N - i - 1 < 3):
                    continue
                # Lot complet : rejet et moyenne, cumulés avec les lots précédents
                for c in range(C):
                    wt = np.array([g.weight[c] for g in order[start:i + 1]])
                    img, lo, hi, cv, used = integrate(
                        [p.plane(c) for p in planes], wt, s.rejection, kap, s.combine == "median", None if rejs is None else rejs[start:],
                        lambda q, c=c: self.progress(span * (0.75 * (i + 1) + 0.25 * (start + len(planes) * (c + q) / C)) / N, f"{tag}Intégration"))
                    ok = np.isfinite(img) & (cv > 0)
                    acc[c][ok] += img[ok] * cv[ok].astype(float)
                    wsum[c] += cv
                    # Couverture géométrique : les rejets ponctuels n'y comptent pas
                    rej += (lo + hi) * len(planes) / (C * N)
                    cov += (cv / wt.sum() + lo + hi) * len(planes) / (C * N)
                planes, start = [], i + 1
            hole = wsum <= 0
            out = np.where(hole, np.nan, acc / np.where(hole, 1, wsum)).astype(np.float32)
            del acc, wsum, hole
            m = np.max([f.weight for f in order], 0)
            for f in order:
                f.weight = (np.array(f.weight) / m).tolist()
            hist = [f"Empilement de {N} brutes, rejet {used}, normalisation {s.normalization}, ponderation {s.weighting}"]
            if s.drizzle:
                out = self._drizzle(out, order, rejs, tag)
                hist.append(f"Drizzle x{s.drizzle:g}, pixfrac {s.pixfrac:g}")
        exps = [f.meta.get("exposure") or 0 for f in order]
        meta = {k: v for k, v in base.meta.items() if k not in ("cfa", "path", "black", "type")}
        meta.update(linear=True, stacked=N, total_exposure=float(sum(exps)), history=hist, filter=filt)
        if s.drizzle and meta.get("pixel"):
            meta["pixel"] /= s.drizzle
        meta["autocrop"] = [int(v * (s.drizzle or 1)) for v in autocrop_box(cov)]
        gain = base.noise[0] / max(S.noise(out[0]), 1e-12)
        self.log(f"{tag}{N}/{len(allf)} brutes empilées ({sum(exps) / 60:.0f} min), rejet {used} : {100 * rej.mean():.2f} % des pixels, "
                 f"bruit divisé par {gain:.1f}")
        return Result(io.Image(out, meta), filt or "image", allf, rej.astype(np.float32), cov.astype(np.float32))

    def _normalize(self, f, flux, flux0, mesh, bg0, w):
        """Ramène la brute à l'échelle de la référence (en place) : photométrie des
        étoiles pour le gain, différence des fonds de ciel pour le décalage."""
        C, H, W = w.shape
        f.gain, off = [], []
        for c in range(C):
            g = 1.0
            if self.s.normalization != "none" and flux is not flux0:
                ok = np.isfinite(flux[c]) & np.isfinite(flux0[c]) & (flux[c] > 0) & (flux0[c] > 0)
                if ok.sum() >= 8:
                    r, wt = flux0[c][ok] / flux[c][ok], np.sqrt(flux0[c][ok])
                    # Médiane pondérée : les étoiles faibles pèsent moins
                    o = np.argsort(r)
                    cw = np.cumsum(wt[o])
                    g = float(r[o][np.searchsorted(cw, cw[-1] / 2)])
                    if not 0.1 < g < 10:
                        g = 1.0
            d = np.zeros_like(mesh[c])
            if self.s.normalization != "none" and flux is not flux0:
                diff = bg0[c] - g * mesh[c]
                if np.isfinite(diff).any():
                    d = np.full_like(diff, np.nanmedian(diff))
                    if self.s.normalization == "local":
                        d = S.fill_mesh(diff).astype(np.float32)
            f.gain.append(g)
            off.append(d)
            w[c] = w[c] * np.float32(g) + (K.upsample_mesh(d, H, W) if d.any() else 0)
        f.offset = np.stack(off).astype(np.float32)

    def _weight(self, f):
        w = np.ones(len(f.gain))
        if self.s.weighting != "none":
            w = 1 / np.maximum(np.array(f.noise) * f.gain, 1e-9) ** 2
            if self.s.weighting == "psf":
                w = w / f.fwhm ** 2          # SNR d'une source ponctuelle limitée par le fond
        f.weight = w.tolist()

    def _plan(self, N, C, H, W):
        """(type de stockage, brutes par lot) selon la place libre.

        Des centaines de poses courtes pèsent vite 100 Go : au-delà de 20 Go on
        stocke en 16 bits flottants (pas très inférieur au bruit d'une brute), et
        si cela ne tient toujours pas on empile par lots.
        """
        base = Path(self.s.cache_dir or tempfile.gettempdir())
        base.mkdir(parents=True, exist_ok=True)
        room = shutil.disk_usage(base).free * 0.8 - (N * H * W if self.s.drizzle else 0)
        one = C * H * W * 4
        dtype = np.float32
        if self.s.compact or N * one > min(20e9, room):
            dtype, one = np.float16, one // 2
        size = N if N * one <= room else int(room // one)
        if size < min(N, 15):
            raise PipelineError(f"Espace disque insuffisant dans {base} : il faut au moins {min(N, 15) * one / 0.8e9:.0f} Go libres. "
                                "Choisissez un autre dossier temporaire dans les réglages avancés.")
        if size < N:
            size = int(np.ceil(N / np.ceil(N / size)))
            self.log(f"Empilement par lots de {size} brutes, faute de place sur le disque.")
        return dtype, size

    def _drizzle(self, stack, frames, rejs, tag):
        s, scale = self.s, float(self.s.drizzle)
        C, H, W = stack.shape
        OH, OW = int(round(H * scale)), int(round(W * scale))
        bands = 4 * numba.get_num_threads()
        acc, wgt = np.zeros((C, OH, OW), np.float64), np.zeros((C, OH, OW), np.float32)
        for i, (f, fut) in enumerate(_prefetch(self._load_rgb, frames)):
            self.progress(0.8 + 0.2 * i / len(frames), f"{tag}Drizzle {i + 1}/{len(frames)}")
            img = fut.result()
            mosaic = self.calibrate(img)
            cfa = img.meta.get("cfa")
            t = f.transform
            K.drizzle_add(acc, wgt, mosaic, io.cfa_array(cfa) if cfa else np.full((2, 2), -1), t.to_ref, t.norm_src,
                          t.to_src, t.norm_ref, scale, float(s.pixfrac), np.array(f.gain, float), f.offset,
                          np.array(f.weight, float), rejs[i][:], bands)
        # Pixels jamais atteints : repris de l'empilement classique
        hole = wgt <= 0
        out = np.where(hole, 0, acc / np.where(hole, 1, wgt)).astype(np.float32)
        if hole.any():
            zero = np.zeros((3, 10))
            zero[0, 1] = zero[1, 2] = 1 / scale
            zero[0, 0] = zero[1, 0] = 0.5 / scale - 0.5
            zero[2, 0] = 1
            up = K.warp_lanczos(stack, zero, np.array([0.0, 0.0, 1.0]), OH, OW, 0.3)
            out[hole] = up[hole]
            inside = np.isfinite(up)
            frac = float((hole & inside).sum() / max(inside.sum(), 1))
            if frac > 0.02:
                self.warn(f"Drizzle : {100 * frac:.0f} % des pixels sans donnée, comblés par l'empilement classique. "
                          "Il faut plus de brutes décalées, une échelle plus faible ou un pixfrac plus grand.")
        return out


def autocrop_box(cov: np.ndarray, level: float = 0.6) -> tuple[int, int, int, int]:
    """Rectangle (x0, y0, x1, y1) où la couverture dépasse `level` partout sur les bords."""
    ok = cov >= level
    H, W = ok.shape
    x0, y0, x1, y1 = 0, 0, W, H
    while x1 - x0 > W // 4 and y1 - y0 > H // 4:
        edge = {"t": ok[y0, x0:x1].mean(), "b": ok[y1 - 1, x0:x1].mean(), "l": ok[y0:y1, x0].mean(), "r": ok[y0:y1, x1 - 1].mean()}
        k = min(edge, key=edge.get)
        if edge[k] >= 0.995:
            break
        y0, y1, x0, x1 = y0 + (k == "t"), y1 - (k == "b"), x0 + (k == "l"), x1 - (k == "r")
    return x0, y0, x1, y1


def write_report(results: list[Result], path) -> None:
    rows = [f.row() for r in results for f in r.frames]
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, rows[0].keys(), delimiter=";")
        w.writeheader()
        w.writerows(rows)


def classify(paths, log=print, progress=None) -> dict[str, list[str]]:
    """Range des fichiers par type ; sans indication, une image est une brute."""
    out = {k: [] for k in ("light", "dark", "flat", "bias", "darkflat")}
    paths = [Path(p) for p in paths]
    # Les télescopes connectés rangent des JPEG et leur propre empilement à côté des brutes
    raws = any(p.suffix.lower() not in io.PIC_EXT for p in paths)
    skipped = 0
    for i, p in enumerate(paths):
        if progress:
            progress(i / len(paths), "Tri des fichiers…")
        try:
            if raws and p.suffix.lower() in io.PIC_EXT:
                skipped += 1
                continue
            m = io.peek(p)
            if m.get("stacked", 0) > 1 or p.name.lower().startswith("stacked"):
                skipped += 1
                continue
            out[m.get("type") or "light"].append(str(p))
        except io.ImageError as e:
            log(f"✗ {e}")
    if skipped:
        log(f"{skipped} fichiers ignorés : aperçus JPEG et images déjà empilées.")
    return out
