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


def test_batches_match_single_pass(tmp_path, monkeypatch):
    sky = synth.Sky()
    files, _, _ = synth.session(tmp_path / "s", sky, n=36, ncal=2)
    from astrostack import pipeline
    kw = dict(reference=files["lights"][0])
    a, = Pipeline(Settings(**kw)).run(files["lights"], files["bias"], files["darks"], files["flats"])
    from collections import namedtuple
    du = namedtuple("du", "free")
    # Place pour 18 brutes compactes environ
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda p: du(int(18.5 * 3 * 400 * 600 * 2 / 0.8)))
    log = []
    b, = Pipeline(Settings(**kw), log.append).run(files["lights"], files["bias"], files["darks"], files["flats"])
    assert any("lots de 18" in m for m in log)
    assert b.image.meta["stacked"] == a.image.meta["stacked"] == sum(f.status == "ok" for f in a.frames)
    d = (a.image.data - b.image.data)[:, 40:-40, 40:-40]
    assert np.std(d) < 0.5 * S.noise(a.image.data[0])
    assert np.allclose(a.coverage, b.coverage, atol=0.05)
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda p: du(10 ** 6))
    with pytest.raises(PipelineError, match="disque"):
        Pipeline(Settings(**kw)).run(files["lights"])


def test_seestar_folder(tmp_path):
    """Brutes, JPEG et empilement de l'appareil mélangés ; rotation de champ alt-azimutale."""
    sky = synth.Sky()
    cam = synth.Camera(sky)
    cam.dark[:] = 0
    cam.flat[:] = 1
    d = tmp_path / "M 42_sub"
    d.mkdir()
    for i in range(12):
        p = synth.write(d / f"Light_M 42_10.0s_IRCUT_2026010{i % 9}-{i:06}.fit", cam.light(angle=3.0 * i, dx=i, dy=-i), "Light", 10.0, INSTRUME="Seestar S30 Pro")
        io.save(synth.image(np.zeros((3, 8, 8))), p.replace(".fit", "_thn.jpg"))
    synth.write(d / "Stacked_12_M 42_10.0s.fit", np.zeros((3, 400, 600), np.uint16), "Light", 10.0, cfa=False)
    log = []
    c = classify(io.scan(d), log.append)
    assert [len(v) for v in c.values()] == [12, 0, 0, 0, 0] and "13 fichiers" in log[0]
    assert io.peek(c["light"][0])["seestar"]
    r, = Pipeline(Settings()).run(c["light"])
    assert r.image.meta["stacked"] == 12
    ref = next(f for f in r.frames if f.transform.rms == 0)
    assert 9 <= float(max(f.transform.rotation for f in r.frames) - ref.transform.rotation) <= 24    # au milieu des 33°
    x0, y0, x1, y1 = r.image.meta["autocrop"]
    assert (x1 - x0) * (y1 - y0) > 0.4 * 400 * 600
    assert np.isfinite(r.image.data[:, y0:y1, x0:x1]).mean() > 0.999
