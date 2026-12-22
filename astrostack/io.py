"""Lecture / écriture d'images : FITS, XISF, RAW d'appareils photo, TIFF, PNG, JPEG.

En mémoire, une image est un tableau float32 (canaux, hauteur, largeur), la ligne 0
étant en haut, avec 1.0 = saturation du capteur.
"""
from __future__ import annotations

import os
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FITS_EXT = {".fit", ".fits", ".fts", ".fz"}
RAW_EXT = {".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".dng", ".raf",
           ".orf", ".rw2", ".pef", ".srw", ".raw"}
PIC_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
ALL_EXT = FITS_EXT | RAW_EXT | PIC_EXT | {".xisf"}
CFA_PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")


class ImageError(Exception):
    """Erreur de fichier destinée à être montrée telle quelle à l'utilisateur."""


@dataclass
class Image:
    data: np.ndarray                      # (C, H, W) float32
    meta: dict = field(default_factory=dict)
    # clés usuelles : exposure, gain, temperature, filter, type, object, date,
    # cfa (motif de Bayer, si mosaïque), black (piédestal), linear, history

    @property
    def shape(self):
        return self.data.shape

    def copy(self):
        return Image(self.data.copy(), _copy_meta(self.meta))


def _copy_meta(m):
    return {k: (list(v) if isinstance(v, list) else v) for k, v in m.items()}


def cfa_array(pattern: str) -> np.ndarray:
    return np.array(["RGB".index(c) for c in pattern], np.int64).reshape(2, 2)


def _normalize(a: np.ndarray) -> np.ndarray:
    """Vers float32 [0, 1] suivant la profondeur du fichier."""
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255
    if a.dtype.kind in "ui":
        # Le BZERO des FITS 16 bits est déjà appliqué par astropy (uint16)
        top = 65535.0 if a.dtype.itemsize == 2 else float(np.iinfo(np.uint32).max)
        return (a / top).astype(np.float32)
    f = a.astype(np.float32)
    m = np.nanmax(f) if f.size else 0
    # Flottants en ADU 16 bits : une image normalisée peut dépasser un peu 1
    return f / 65535 if m > 10 else f


def _to_chw(a: np.ndarray, name: str) -> np.ndarray:
    if a.ndim == 2:
        return a[None]
    if a.ndim == 3:
        if a.shape[0] in (1, 3):
            return a
        if a.shape[0] == 4:
            return a[:3]
        if a.shape[2] in (1, 3, 4):
            return np.moveaxis(a[..., :3], 2, 0)
        if a.shape[2] == 2:                # gris + alpha
            return a[None, ..., 0]
    raise ImageError(f"{name} : dimensions non prises en charge {a.shape}")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def frame_type(text: str) -> str | None:
    """Type de brute d'après IMAGETYP ou un nom de fichier/dossier."""
    t = text.lower()
    if t.startswith("light"):             # « Light_Flat Galaxy… » reste une brute
        return "light"
    for key, words in (("darkflat", ("darkflat", "dark flat", "flatdark", "flat dark", "dark_flat", "flat_dark")),
                       ("bias", ("bias", "offset", "zero")), ("flat", ("flat",)),
                       ("dark", ("dark",)), ("light", ("light", "brute", "object", "science"))):
        if any(w in t for w in words):
            return key
    return None


def _fits_meta(h) -> dict:
    get = h.get
    meta = {"exposure": _num(get("EXPTIME", get("EXPOSURE"))), "gain": _num(get("GAIN", get("ISOSPEED"))),
            "temperature": _num(get("CCD-TEMP")), "filter": str(get("FILTER") or "").strip(),
            "object": str(get("OBJECT") or "").strip(), "date": str(get("DATE-OBS") or "").strip(),
            "type": frame_type(str(get("IMAGETYP") or get("FRAME") or "")),
            "focal": _num(get("FOCALLEN")), "pixel": _num(get("XPIXSZ"))}
    n = _num(get("STACKCNT"))
    if n:
        meta["stacked"] = int(n)
    if "seestar" in " ".join(str(get(k) or "") for k in ("INSTRUME", "TELESCOP", "CREATOR")).lower():
        meta["seestar"] = True
    if get("ASLINEAR") is not None:
        meta["linear"] = bool(get("ASLINEAR"))
    p = str(get("BAYERPAT") or get("COLORTYP") or "").strip().upper()
    if p in CFA_PATTERNS:
        a = np.array(list(p)).reshape(2, 2)
        a = np.roll(a, (-int(_num(get("YBAYROFF")) or 0), -int(_num(get("XBAYROFF")) or 0)), (0, 1))
        meta["cfa"] = "".join(a.ravel())
    return meta


def _load_fits(path) -> Image:
    from astropy.io import fits
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None and hdu.data.dtype.names is None and hdu.data.ndim >= 2:
                a = np.squeeze(hdu.data) if hdu.data.ndim > 3 else hdu.data
                hdr = hdu.header.copy()
                break
        else:
            raise ImageError(f"{Path(path).name} : aucune image dans ce FITS")
        if hdu is not hdul[0]:
            for k in ("BAYERPAT", "IMAGETYP", "EXPTIME", "GAIN", "ROWORDER", "OBJECT", "FILTER", "CCD-TEMP"):
                if k not in hdr and k in hdul[0].header:
                    hdr[k] = hdul[0].header[k]
    data = _to_chw(np.asarray(a), Path(path).name)
    if str(hdr.get("ROWORDER", "")).upper().startswith("BOTTOM"):
        data = data[:, ::-1]
    data = data if hdr.get("ASLINEAR") is None else data.astype(np.float32)   # nos fichiers : déjà [0, 1]
    data = _normalize(data) if hdr.get("ASLINEAR") is None else data
    meta = _fits_meta(hdr)
    if data.shape[0] == 3:
        meta.pop("cfa", None)
    return Image(np.ascontiguousarray(data, np.float32), meta)


def _raw_meta(raw) -> dict:
    o = getattr(raw, "other", None)       # absent des anciennes versions de rawpy
    if o is None:
        return {}
    ts = getattr(o, "timestamp", None)
    return {"exposure": round(float(o.shutter_speed), 6), "gain": float(o.iso_speed), "date": ts.isoformat() if ts else ""}


def _load_raw(path) -> Image:
    import rawpy
    try:
        raw = rawpy.imread(str(path))
    except rawpy.LibRawError as e:
        raise ImageError(f"{Path(path).name} : RAW illisible ({e})") from e
    with raw:
        meta = {"type": None}
        meta.update(_raw_meta(raw))
        white = float(raw.white_level or 65535)
        names = raw.color_desc.decode()
        if raw.raw_pattern is not None and raw.raw_pattern.shape == (2, 2):
            pat = "".join(names[i] for i in raw.raw_colors_visible[:2, :2].ravel())
            if pat in CFA_PATTERNS:
                meta["cfa"] = pat
                meta["black"] = float(np.mean(raw.black_level_per_channel)) / white
                return Image((raw.raw_image_visible.astype(np.float32) / white)[None], meta)
        # X-Trans et capteurs non Bayer : dématriçage linéaire par LibRaw
        rgb = raw.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16, user_wb=[1, 1, 1, 1],
                              output_color=rawpy.ColorSpace.raw, user_flip=0)
    return Image(np.ascontiguousarray(np.moveaxis(rgb, 2, 0), np.float32) / 65535, meta)


def _load_picture(path) -> Image:
    p = Path(path)
    if p.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        with tifffile.TiffFile(path) as t:
            a = t.asarray()
            linear = "ASLINEAR=1" in (t.pages[0].description or "")
    else:
        from PIL import Image as PIL
        with PIL.open(path) as im:
            if im.mode in ("P", "CMYK", "RGBA", "LA", "1"):
                im = im.convert("RGB")
            a = np.asarray(im)
            a = a.astype(np.uint16) if a.dtype == np.int32 else a
        linear = False
        if p.suffix.lower() == ".png" and a.dtype == np.uint8:
            # Pillow réduit les PNG couleur 16 bits à 8 bits : relecture fidèle
            import imagecodecs
            b = imagecodecs.png_decode(p.read_bytes())
            a = b if b.dtype == np.uint16 else a
    return Image(np.ascontiguousarray(_normalize(_to_chw(a, p.name))), {"type": None, "linear": linear})


_XT = {"UInt8": "u1", "UInt16": "<u2", "UInt32": "<u4", "Float32": "<f4", "Float64": "<f8"}


def _load_xisf(path) -> Image:
    name = Path(path).name
    with open(path, "rb") as f:
        head = f.read(16)
        if head[:8] != b"XISF0100":
            raise ImageError(f"{name} : ce n'est pas un fichier XISF monolithique")
        root = ET.fromstring(f.read(struct.unpack("<I", head[8:12])[0]).rstrip(b"\0"))
        im = next((e for e in root.iter() if e.tag.split("}")[-1] == "Image"), None)
        if im is None:
            raise ImageError(f"{name} : aucune image")
        loc = im.get("location", "").split(":")
        if loc[0] != "attachment" or im.get("sampleFormat") not in _XT:
            raise ImageError(f"{name} : variante XISF non prise en charge")
        f.seek(int(loc[1]))
        buf = f.read(int(loc[2]))
    dt = np.dtype(_XT[im.get("sampleFormat")])
    comp = im.get("compression")
    if comp:
        import imagecodecs
        c = comp.split(":")
        size = int(c[1])
        codec = c[0].replace("+sh", "")
        if codec == "zlib":
            import zlib
            buf = zlib.decompress(buf)
        elif codec in ("lz4", "lz4hc"):
            buf = imagecodecs.lz4_decode(buf, out=size)
        elif codec == "zstd":
            buf = imagecodecs.zstd_decode(buf)
        else:
            raise ImageError(f"{name} : compression {comp} non prise en charge")
        if c[0].endswith("+sh"):
            buf = np.frombuffer(buf, np.uint8).reshape(int(c[2]), -1).T.tobytes()
    w, h, ch = (int(v) for v in im.get("geometry").split(":"))
    a = np.frombuffer(buf, dt)
    a = a.reshape(h, w, ch).transpose(2, 0, 1) if im.get("pixelStorage", "Planar").lower() == "normal" \
        else a.reshape(ch, h, w)
    hdr = {e.get("name"): (e.get("value") or "").strip("' ") for e in im if e.tag.split("}")[-1] == "FITSKeyword"}
    meta = _fits_meta(hdr) if hdr else {"type": None}
    for e in im:
        if e.tag.split("}")[-1] == "ColorFilterArray" and e.get("pattern") in CFA_PATTERNS:
            meta["cfa"] = e.get("pattern")
    data = _to_chw(a, name)
    if data.shape[0] == 3:
        meta.pop("cfa", None)
    meta.setdefault("linear", True)
    return Image(np.ascontiguousarray(_normalize(data)), meta)


def load(path, cfa: str = "auto") -> Image:
    """Charge une image. cfa : 'auto', 'none' (mono) ou un motif forcé (RGGB…)."""
    ext = Path(path).suffix.lower()
    try:
        if ext in FITS_EXT:
            img = _load_fits(path)
        elif ext == ".xisf":
            img = _load_xisf(path)
        elif ext in RAW_EXT:
            img = _load_raw(path)
        elif ext in PIC_EXT:
            img = _load_picture(path)
        else:
            raise ImageError(f"{Path(path).name} : format non pris en charge")
    except ImageError:
        raise
    except FileNotFoundError as e:
        raise ImageError(f"Fichier introuvable : {path}") from e
    except Exception as e:
        raise ImageError(f"{Path(path).name} : lecture impossible ({e})") from e
    if cfa == "none":
        img.meta.pop("cfa", None)
    elif cfa in CFA_PATTERNS and img.data.shape[0] == 1:
        img.meta["cfa"] = cfa
    img.meta["path"] = str(path)
    return img


def peek(path) -> dict:
    """Métadonnées seules (rapide), pour classer les brutes."""
    ext = Path(path).suffix.lower()
    meta: dict = {}
    if ext in FITS_EXT:
        from astropy.io import fits
        try:
            with fits.open(path) as hdul:
                h = hdul[0].header.copy()
                if h.get("NAXIS", 0) == 0 and len(hdul) > 1:
                    h.update({k: v for k, v in hdul[1].header.items() if k not in ("", "COMMENT", "HISTORY")})
                meta = _fits_meta(h)
        except Exception as e:
            raise ImageError(f"{Path(path).name} : FITS illisible ({e})") from e
    elif ext in RAW_EXT:
        try:
            import rawpy
            with rawpy.imread(str(path)) as raw:
                meta = _raw_meta(raw)
        except Exception as e:
            raise ImageError(f"{Path(path).name} : RAW illisible ({e})") from e
    p = Path(path)
    # Seuls le nom et le dossier parent comptent : plus haut, le mot serait fortuit
    meta["type"] = meta.get("type") or frame_type(p.name) or frame_type(p.parent.name)
    return meta


def scan(folder) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in ALL_EXT and p.is_file()
                  and not p.name.startswith("."))


def save(img: Image, path, bits: int | None = None, quality: int = 95) -> None:
    """Enregistre selon l'extension. bits : 16 ou 32 (FITS/TIFF/XISF), 8 ou 16 (PNG)."""
    path = Path(path)
    ext = path.suffix.lower()
    d = np.nan_to_num(img.data, nan=0.0, posinf=1.0, neginf=0.0)
    linear = bool(img.meta.get("linear"))
    tmp = path.with_name(path.stem + ".partiel" + path.suffix)   # jamais de fichier final tronqué

    def ints(n):
        t = np.uint8 if n == 8 else np.uint16
        return (np.clip(d, 0, 1) * np.iinfo(t).max + 0.5).astype(t)

    try:
        if ext in (".fit", ".fits", ".fts"):
            from astropy.io import fits
            a = ints(16) if bits == 16 else d.astype(np.float32)
            hdu = fits.PrimaryHDU(a[0] if a.shape[0] == 1 else a)
            h = hdu.header
            h["ROWORDER"] = "TOP-DOWN"
            h["CREATOR"] = "AstroStack"
            if bits != 16:
                h["ASLINEAR"] = (linear, "AstroStack: donnees lineaires, 1.0 = saturation")
            for key, k in (("EXPTIME", "exposure"), ("LIVETIME", "total_exposure"), ("STACKCNT", "stacked"),
                           ("GAIN", "gain"), ("CCD-TEMP", "temperature"), ("FILTER", "filter"), ("OBJECT", "object"),
                           ("DATE-OBS", "date"), ("FOCALLEN", "focal"), ("XPIXSZ", "pixel"), ("BAYERPAT", "cfa")):
                v = img.meta.get(k)
                if v not in (None, ""):
                    h[key] = v.encode("ascii", "replace").decode() if isinstance(v, str) else v
            for line in img.meta.get("history", []):
                h.add_history(line.encode("ascii", "replace").decode())
            hdu.writeto(tmp, overwrite=True)
        elif ext == ".xisf":
            _save_xisf(ints(16) if bits == 16 else d.astype("<f4"), tmp)
        elif ext in (".tif", ".tiff"):
            import tifffile
            a = d.astype(np.float32) if bits == 32 else ints(16)
            a = a[0] if a.shape[0] == 1 else np.moveaxis(a, 0, 2)
            tifffile.imwrite(tmp, a, photometric="rgb" if a.ndim == 3 else "minisblack", compression="zlib",
                             description="AstroStack ASLINEAR=%d" % linear)
        elif ext == ".png":
            import imagecodecs
            a = ints(8 if bits == 8 else 16)
            a = a[0] if a.shape[0] == 1 else np.moveaxis(a, 0, 2)
            tmp.write_bytes(imagecodecs.png_encode(np.ascontiguousarray(a)))
        elif ext in (".jpg", ".jpeg"):
            from PIL import Image as PIL
            a = ints(8)
            PIL.fromarray(a[0] if a.shape[0] == 1 else np.moveaxis(a, 0, 2)).save(tmp, "JPEG", quality=quality, subsampling=0)
        else:
            raise ImageError(f"Format d'enregistrement non pris en charge : {ext or path.name}")
        os.replace(tmp, path)
    except OSError as e:
        raise ImageError(f"Enregistrement impossible : {e}") from e
    finally:
        tmp.unlink(missing_ok=True)


def _save_xisf(a, path):
    c, h, w = a.shape
    fmt = {"<f4": "Float32", "<u2": "UInt16"}[a.dtype.str]
    bounds = ' bounds="0:1"' if fmt == "Float32" else ""
    size, pos = a.nbytes, 4096
    xml = ('<?xml version="1.0" encoding="UTF-8"?><xisf version="1.0" xmlns="http://www.pixinsight.com/xisf">'
           f'<Image geometry="{w}:{h}:{c}" sampleFormat="{fmt}"{bounds} colorSpace="{"RGB" if c == 3 else "Gray"}" '
           f'location="attachment:{pos}:{size}"/><Metadata><Property id="XISF:CreatorApplication" type="String">'
           'AstroStack</Property></Metadata></xisf>').encode()
    with open(path, "wb") as f:
        f.write((b"XISF0100" + struct.pack("<II", len(xml), 0) + xml).ljust(pos, b"\0"))
        f.write(a.tobytes())
