"""Séances complètes, comparées au ciel vrai."""
import numpy as np
import pytest

from astrostack import io, kernels as K, stars as S
from astrostack.pipeline import Cancelled, Pipeline, PipelineError, Settings, classify, write_report

from . import synth


def truth(sky, **kw):
    return sky.scene(**kw)


def check(res, sky, cam):
    """Positions, photométrie et fond du résultat face à la vérité."""
    img = res.image.data
    t = truth(sky) * np.median(cam.flat)      # le flat est normalisé à sa médiane
    b = 25
    inner = (slice(b, -b), slice(b, -b))
    for c in range(len(img)):
        d = (img[c] - np.nanmedian(img[c]))[inner]
        r = (t[c] - np.median(t[c]))[inner]
        faint = (r < 0.02) & np.isfinite(d)
        assert np.abs((d - r)[faint]).std() < 1.2e-3
    # Photométrie d'ouverture : insensible au léger élargissement par le dématriçage
    x, y = sky.x, sky.y
    f, f0 = (K.aperture_flux(np.ascontiguousarray(p, np.float32), x, y, 6.0) for p in (S.luminance(img), t.mean(0)))
    ok = np.isfinite(f) & (f0 > 0.3) & (sky.flux < 4)
    assert ok.sum() > 20
    assert np.median(f[ok] / f0[ok]) == pytest.approx(1, abs=0.02)
    assert np.std(f[ok] / f0[ok]) < 0.05


@pytest.mark.parametrize("color", [True, False])
def test_full_session(tmp_path, color):
    sky = synth.Sky(color=color)
    files, poses, cam = synth.session(tmp_path / "s", sky)
    p = Pipeline(Settings(reference=files["lights"][0]))
    res, = p.run(**files)
    assert sum(f.status == "ok" for f in res.frames) >= 11
    check(res, sky, cam)
    # 12 poses : le gain en bruit doit approcher sqrt(12) = 3.5
    one = p._prepare(io.load(files["lights"][0]))[0]
    gain = S.noise(one[0]) / S.noise(res.image.data[0])
    assert gain > 2.6
    assert not np.isnan(res.image.data[:, 40:-40, 40:-40]).any()
    write_report([res], tmp_path / "r.csv")
    assert len((tmp_path / "r.csv").read_text("utf-8-sig").splitlines()) == 13


def test_drizzle(tmp_path):
    sky = synth.Sky()
    files, _, _ = synth.session(tmp_path / "s", sky, n=24, fwhm=2.0)
    res, = Pipeline(Settings(reference=files["lights"][0], drizzle=2, pixfrac=1.0)).run(**files)
    img = res.image.data
    assert img.shape == (3, 800, 1200)
    st = S.detect(S.luminance(np.nan_to_num(img)))
    # position : centre de pixel (x + 0.5)·2 - 0.5
    x, y = (sky.x + .5) * 2 - .5, (sky.y + .5) * 2 - .5
    d = np.hypot(st.x[:60, None] - x, st.y[:60, None] - y).min(1)
    assert np.median(d) < 0.15
    # Bayer drizzle : étoiles pas plus larges que l'empilement interpolé
    flat, = Pipeline(Settings(reference=files["lights"][0])).run(**files)
    assert st.fwhm / 2 < S.detect(S.luminance(np.nan_to_num(flat.image.data))).fwhm * 1.05


def test_filters_are_split_and_aligned(tmp_path):
    sky = synth.Sky(color=False)
    a, _, _ = synth.session(tmp_path / "a", sky, n=5)
    b, _, _ = synth.session(tmp_path / "b", sky, n=5, seed=9)
    from astropy.io import fits
    for f, fl in ((a, "Ha"), (b, "OIII")):
        for p in f["lights"] + f["flats"]:
            fits.setval(p, "FILTER", value=fl)
    r = Pipeline(Settings()).run(a["lights"] + b["lights"], a["bias"], a["darks"], a["flats"] + b["flats"])
    assert [x.name for x in r] == ["Ha", "OIII"]
    s, t = (S.detect(np.nan_to_num(x.image.data[0])) for x in r)
    d = np.hypot(s.x[:40, None] - t.x, s.y[:40, None] - t.y).min(1)
    assert np.median(d) < 0.1


def test_lights_only_and_bad_frames(tmp_path):
    sky = synth.Sky()
    files, _, cam = synth.session(tmp_path / "s", sky, n=7)
    lights = files["lights"]
    synth.write(lights[3], cam.light(fwhm=7.0), "Light", 120.0)            # défocalisée
    synth.write(lights[4], cam.expose(np.full((400, 600), 0.05)), "Light", 120.0)   # nuages
    open(lights[5], "wb").write(b"casse")
    log = []
    res, = Pipeline(Settings(), log.append).run(lights)
    bad = {f.path: f.status for f in res.frames if f.status != "ok"}
    assert res.image.meta["stacked"] == 4
    assert "larges" in bad[lights[3]]
    assert any("illisible" in m or "impossible" in m for m in log)


def test_errors_and_cancel(tmp_path):
    sky = synth.Sky()
    files, _, _ = synth.session(tmp_path / "s", sky, n=3, ncal=2)
    with pytest.raises(PipelineError, match="deux brutes"):
        Pipeline().run(files["lights"][:1])
    synth.write(tmp_path / "d.fits", np.zeros((10, 10), np.uint16), "Dark", 120.0)
    with pytest.raises(PipelineError, match="dimensions"):
        Pipeline().run(files["lights"], darks=[tmp_path / "d.fits"])

    def stop(f, m):
        if f > at:
            raise Cancelled
    s = Settings(cache_dir=str(tmp_path / "c"), drizzle=1.0, compact=True)
    for at in (0.03, 0.5, 0.8, 0.95):
        with pytest.raises(Cancelled):
            Pipeline(s, progress=stop).run(files["lights"], files["bias"])
        assert not list((tmp_path / "c").iterdir())
    at = 2
    Pipeline(s, progress=stop).run(files["lights"], files["bias"])
    assert not list((tmp_path / "c").iterdir())
    c = classify(io.scan(tmp_path / "s"))
    assert [len(c[k]) for k in ("light", "dark", "flat", "bias")] == [3, 2, 2, 2]
