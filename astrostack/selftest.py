"""Vérifie une installation : fabrique une petite séance, l'empile, la traite et l'enregistre."""
import tempfile
from pathlib import Path

import numpy as np

from . import io, process
from .pipeline import Pipeline, Settings


def run(log=print) -> None:
    r = np.random.default_rng(0)
    h, w = 300, 400
    x, y, f = r.uniform(5, w - 5, 90), r.uniform(5, h - 5, 90), r.uniform(0.02, 0.4, 90)
    yy, xx = np.mgrid[0:h, 0:w]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        paths = []
        for i in range(5):
            dx, dy = (r.uniform(-4, 4, 2) if i else (0, 0))
            a = 0.02 + r.normal(0, 5e-4, (h, w))
            for xi, yi, fi in zip(x + dx, y + dy, f):
                a += fi * np.exp(-((xx - xi) ** 2 + (yy - yi) ** 2) / 2.6)
            p = Path(d) / f"light_{i}.fits"
            io.save(io.Image(a[None].astype(np.float32), {"cfa": "RGGB", "linear": True, "exposure": 60.0}), p)
            paths.append(p)
        res, = Pipeline(Settings(drizzle=1.0), log).run(paths)
        assert res.image.meta["stacked"] == 5, "des brutes ont été perdues"
        out = process.auto_process(res.image, log=log)
        for name, bits in (("a.fits", 32), ("a.xisf", 32), ("a.tif", 16), ("a.png", 16), ("a.jpg", None)):
            io.save(out, Path(d) / name, bits)
            back = io.load(Path(d) / name)
            assert np.abs(back.data - out.data).mean() < 0.03, f"relecture incorrecte : {name}"
        import imagecodecs
        import rawpy                                    # noqa: F401  (présence de LibRaw)
        for c in ("lz4", "zstd", "lzw", "deflate"):
            assert getattr(imagecodecs, c.upper()).available, f"codec absent : {c}"
    log("AUTOTEST OK")
