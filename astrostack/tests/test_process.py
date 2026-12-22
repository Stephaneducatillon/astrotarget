"""Traitements : propriétés mesurables, sur images à vérité connue."""
import numpy as np
import pytest

from astrostack import process as X, stars as S

from . import synth


@pytest.fixture(scope="module")
def field():
    sky = synth.Sky()
    r = np.random.default_rng(0)
    t = sky.scene(fwhm=3.5)
    return sky, t, synth.image(t + 0.02 + r.normal(0, 5e-4, t.shape))


def stretched(img):
    return X.apply(img, "autostretch")


@pytest.mark.parametrize("pid", list(X.PROCESSES))
@pytest.mark.parametrize("c", [1, 3])
def test_every_process_runs_with_defaults(field, pid, c):
    img = synth.image(field[2].data[:c].copy(), linear=True, autocrop=[5, 5, 500, 300])
    img.data[:, 0, :] = np.nan
    if X.PROCESSES[pid].linear is False:
        img = stretched(img)
    before = img.data.copy()
    if c == 1 and pid in ("color", "scnr", "saturation"):
        with pytest.raises(X.ProcessError):
            X.apply(img, pid)
        return
    out = X.apply(img, pid)
    assert np.isfinite(out.data).all() and out.data.dtype == np.float32
    assert np.array_equal(before, img.data, equal_nan=True)      # l'entrée est intacte
    assert X.recipe(out)[-1]["id"] == pid


@pytest.mark.parametrize("model", ["rbf", "poly"])
def test_gradient_removed_nebula_kept(field, model):
    _, t, img = field
    h, w = t.shape[1:]
    yy, xx = np.mgrid[0:h, 0:w]
    grad = 0.02 * xx / w + 0.01 * (yy / h) ** 2
    out = X.apply(synth.image(img.data + grad), "gradient", model=model)
    e = out.data - t
    faint = t.max(0) < 1e-3
    res = [np.median(e[1][faint & (xx // 100 == i) & (yy // 100 == j)]) for i in range(6) for j in range(4) if (faint & (xx // 100 == i) & (yy // 100 == j)).sum() > 500]
    assert np.ptp(res) < 0.05 * np.ptp(grad)
    # sommet de la nébuleuse conservé
    c = (slice(h // 2 - 15, h // 2 + 15), slice(w // 2 - 15, w // 2 + 15))
    ok = t[1][c] < 0.012
    assert np.median((e[1][c])[ok]) - np.median(res) > -0.0012


def test_color(field):
    _, t, img = field
    d = img.data * np.array([0.5, 1, 0.7], np.float32)[:, None, None]
    out = X.apply(synth.image(d), "color")
    assert np.ptp([np.median(c) for c in out.data]) < 2e-4
    st = S.detect(S.luminance(out.data))
    from astrostack import kernels as K
    f = np.array([K.aperture_flux(np.ascontiguousarray(c), st.x[:80], st.y[:80], 5.0) for c in out.data])
    assert np.nanmedian(f[1] / f[0]) == pytest.approx(1, abs=0.07)
    assert np.nanmedian(f[1] / f[2]) == pytest.approx(1, abs=0.07)


def test_deconvolution_sharpens_and_keeps_flux(field):
    _, t, img = field
    out = X.apply(img, "deconv", strength=1.0, protect=0.5)
    a, b = S.detect(S.luminance(img.data)), S.detect(S.luminance(out.data))
    assert b.fwhm < 0.85 * a.fwhm
    assert out.data.sum() == pytest.approx(img.data.sum(), rel=0.02)
    assert out.data.min() > img.data.min() - 2e-3       # pas d'anneaux sombres


@pytest.mark.parametrize("method", ["wavelet", "nlm"])
def test_denoise_gets_closer_to_truth(field, method):
    _, t, img = field
    out = X.apply(img, "denoise", method=method, amount=1.0, chroma=1.0)
    e0, e1 = img.data - 0.02 - t, out.data - 0.02 - t
    bg, star = t.max(0) < 0.012, (t.max(0) > 0.05)
    assert e1[:, bg].std() < 0.5 * e0[:, bg].std()
    assert e1[:, star].std() < 1.5 * e0[:, star].std()   # étoiles non rabotées


@pytest.mark.parametrize("method,scales", [("wavelet", 4), ("wavelet", 6), ("nlm", 4)])
def test_denoise_leaves_no_ring_around_stars(field, method, scales):
    sky, t, img = field
    out = X.apply(img, "denoise", method=method, amount=1.0, chroma=1.0, scales=scales).data.mean(0)
    yy, xx = np.mgrid[0:400, 0:600]
    d = np.full((400, 600), 1e9)
    for x, y in zip(sky.x, sky.y):
        d = np.minimum(d, np.hypot(xx - x, yy - y))
    flat = np.hypot((xx - 300) / 70, (yy - 200) / 45) > 2.6
    sky_level = np.median(out[flat & (d > 25)])
    for r in range(6, 24, 3):
        ring = np.median((out - t.mean(0))[flat & (d >= r) & (d < r + 3)])
        assert abs(ring - sky_level) < 1e-4             # 1/5 du bruit d'une image


@pytest.mark.parametrize("b", [-3.0, -1.0, 0.0, 1.0, 8.0])
def test_ghs_monotonic(b):
    x = np.linspace(0, 1, 2000)
    y = X.ghs_curve(x, 20.0, b, 0.1, 0.05, 0.8)
    assert y[0] == pytest.approx(0) and y[-1] == pytest.approx(1)
    d = np.diff(y)
    assert (d > 0).all() and np.abs(np.diff(d)).max() < 0.2 * d.max()


def test_autostretch_target(field):
    out = X.apply(field[2], "autostretch", target=0.25)
    assert np.median(out.data) == pytest.approx(0.25, abs=0.03)
    assert out.meta["linear"] is False


def test_star_split(field):
    _, t, img = field
    a, b = X.split_stars(img)
    assert np.allclose(a.data + b.data, img.data, atol=1e-6)
    sky = synth.Sky(n=0).scene()
    err = np.abs(a.data[1] - 0.02 - sky[1])
    assert np.percentile(err, 99) < 0.004


def test_star_reduction(field):
    img = stretched(field[2])
    out = X.apply(img, "starreduce", amount=0.8)
    bright = field[1].max(0) > 0.02
    assert out.data[:, bright].mean() < 0.9 * img.data[:, bright].mean()
    assert np.median(np.abs(out.data - img.data)[:, field[1].max(0) < 1e-4]) < 0.01


def test_combine(field):
    m = [synth.image(np.full((1, 8, 8), v)) for v in (.1, .2, .3)]
    assert X.combine("sho", m).data[:, 0, 0] == pytest.approx([.1, .2, .3])
    assert X.combine("hoo", m[:2]).data[:, 0, 0] == pytest.approx([.1, .2, .2])
    with pytest.raises(X.ProcessError, match="Étirez"):
        X.combine("lrgb", [m[0], synth.image(np.zeros((3, 8, 8)))])
    with pytest.raises(X.ProcessError, match="dimensions"):
        X.combine("hoo", [m[0], synth.image(np.zeros((1, 9, 8)))])


def test_auto_and_replay(field):
    log = []
    out = X.auto_process(field[2], log=log.append)
    assert not [l for l in log if l.startswith("⚠")]
    assert 0.1 < np.median(out.data) < 0.3 and out.data.min() >= 0 and out.data.max() <= 1
    again = X.replay(field[2], X.recipe(out))
    assert np.allclose(again.data, out.data, atol=1e-5)
