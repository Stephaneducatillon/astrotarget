"""Fichiers, dématriçage, étoiles, alignement, intégration."""
import numpy as np
import pytest

from astrostack import io, kernels as K, stars as S
from astrostack.integrate import integrate
from astrostack.register import RegistrationError, identity, register

from . import synth


@pytest.mark.parametrize("name,bits,tol", [("a.fits", 32, 0), ("a.fits", 16, 1e-5), ("a.xisf", 32, 0), ("a.xisf", 16, 1e-5),
                                           ("a.tif", 32, 0), ("a.tif", 16, 1e-5), ("a.png", 16, 1e-5), ("a.png", 8, 3e-3)])
@pytest.mark.parametrize("c", [1, 3])
def test_roundtrip(tmp_path, name, bits, tol, c):
    a = np.random.default_rng(0).random((c, 20, 31)).astype(np.float32)
    io.save(synth.image(a), tmp_path / name, bits)
    b = io.load(tmp_path / name)
    assert b.shape == a.shape
    assert np.abs(a - b.data).max() <= tol
    assert [p.name for p in tmp_path.iterdir()] == [name]


def test_fits_saved_with_highlights_keeps_scale(tmp_path):
    io.save(synth.image(np.full((1, 8, 8), 30.0)), tmp_path / "a.fits")
    assert io.load(tmp_path / "a.fits").data.max() == 30


def test_bottom_up_is_flipped(tmp_path):
    a = np.arange(12, dtype=np.uint16).reshape(3, 4)
    p = synth.write(tmp_path / "a.fits", a, "Light", 1.0, ROWORDER="BOTTOM-UP")
    assert np.allclose(io.load(p).data[0] * 65535, a[::-1], atol=1e-2)


def test_corrupt_file_is_a_readable_error(tmp_path):
    for n in ("a.fits", "a.tif", "a.png", "a.xisf", "a.cr2"):
        (tmp_path / n).write_bytes(b"rien")
        with pytest.raises(io.ImageError, match=n):
            io.load(tmp_path / n)


@pytest.mark.parametrize("pat", io.CFA_PATTERNS)
def test_debayer(pat):
    yy, xx = np.mgrid[0:40, 0:50]
    rgb = np.stack([0.3 + 0.004 * xx, 0.5 + 0.003 * yy, 0.2 + 0.002 * (xx + yy)]).astype(np.float32)
    c = io.cfa_array(pat)
    out = K.debayer_edge(np.take_along_axis(rgb, c[yy % 2, xx % 2][None], 0)[0], c)
    assert np.abs(out - rgb)[:, 3:-3, 3:-3].max() < 2e-3


def test_star_measurements():
    r = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(25, 380, 30), np.arange(25, 280, 30))
    x, y = gx.ravel() + r.uniform(-.5, .5, gx.size), gy.ravel() + r.uniform(-.5, .5, gx.size)
    flux = r.uniform(1, 5, len(x))
    img = (synth.render(x, y, flux, 3.2, 300, 400) + 0.05 + r.normal(0, 1e-3, (300, 400))).astype(np.float32)
    st = S.detect(img)
    assert len(st) == len(x)
    d = np.hypot(st.x[:, None] - x, st.y[:, None] - y)
    j = d.argmin(1)
    assert np.sqrt((d.min(1) ** 2).mean()) < 0.03
    assert st.fwhm == pytest.approx(3.2, rel=0.03) and st.roundness > 0.95
    assert np.allclose(st.flux, flux[j], rtol=0.05)


def test_noise_ignores_gradient():
    a = np.random.default_rng(0).normal(0, 0.01, (300, 400)) + np.linspace(0, 1, 400)
    assert S.noise(a.astype(np.float32)) == pytest.approx(0.01, rel=0.05)


@pytest.mark.parametrize("model", ["auto", "similarity", "affine", "homography", "poly3"])
@pytest.mark.parametrize("angle,scale", [(0.5, 1), (180, 1), (73, 1.02)])
def test_register(model, angle, scale):
    r = np.random.default_rng(3)
    ref = r.uniform(0, 1, (250, 2)) * [1200, 800]
    a = scale * np.exp(1j * np.radians(angle))
    z = a * (ref @ [1, 1j]) + 40 + 25j
    src = np.column_stack([z.real, z.imag]) + r.normal(0, 0.05, (250, 2))
    keep = r.random(250) > 0.25                      # étoiles manquantes et intruses
    src = np.concatenate([src[keep], r.uniform(0, 1, (30, 2)) * [1200, 800]])
    t = register(src, ref, (800, 1200), (800, 1200), model)
    assert t.matched > 150
    q = np.column_stack([r.uniform(100, 1100, 50), r.uniform(100, 700, 50)])
    z = a * (q @ [1, 1j]) + 40 + 25j
    assert np.abs(t.ref_to_src(q) - np.column_stack([z.real, z.imag])).max() < 0.12
    assert np.abs(t.src_to_ref(t.ref_to_src(q)) - q).max() < 0.05


def test_register_refuses_unrelated_field():
    r = np.random.default_rng(1)
    with pytest.raises(RegistrationError):
        register(r.uniform(0, 1000, (100, 2)), r.uniform(0, 1000, (100, 2)), (1000, 1000), (1000, 1000))


def test_identity_warp_is_exact():
    a = np.random.default_rng(0).random((1, 40, 50)).astype(np.float32)
    t = identity((40, 50))
    assert np.abs(K.warp_lanczos(a, t.to_src, t.norm_ref, 40, 50, 0.3) - a).max() < 1e-3


@pytest.mark.parametrize("method", ["winsorized", "sigma", "linearfit", "esd", "auto"])
@pytest.mark.parametrize("n", [12, 30])
def test_rejection(method, n):
    r = np.random.default_rng(0)
    a = r.normal(0.1, 0.01, (n, 80, 100)).astype(np.float32)
    bad = np.zeros(a.shape, bool)
    bad[0, :, :50] = True
    if n == 30:
        bad[1, :, 25:75] = True
    a[bad] += 0.3
    a[2, 0, 0] = np.nan
    rej = [np.zeros((80, 100), np.uint8) for _ in range(n)]
    out, lo, hi, cov, _ = integrate(list(a), np.ones(n), method, reject=rej)
    rej = np.array(rej, bool)
    assert rej[bad].mean() > 0.99                     # les traces partent
    assert rej[~bad].mean() < 0.03                    # sans jeter de bonnes données
    assert abs(out.mean() - 0.1) < 5e-4 and out.std() < 0.01 / np.sqrt(n) * 1.15
    assert cov[0, 0] == n - 1 - round((lo + hi)[0, 0] * n)


def test_weighted_mean_and_median():
    a = [np.full((4, 4), v, np.float32) for v in (1, 2, 6)]
    assert np.allclose(integrate(a, [1, 1, 2], "none")[0], 3.75)
    assert np.allclose(integrate(a, [1, 1, 2], "none", median=True)[0], 2)


def test_cosmetic_keeps_stars():
    r = np.random.default_rng(0)
    for step, fwhm in ((1, 2.0), (2, 2.0), (2, 3.0)):
        x, y = r.uniform(10, 290, 60), r.uniform(10, 290, 60)
        clean = synth.render(x, y, r.uniform(0.3, 3, 60), fwhm, 300, 300)
        img = (clean + 0.05 + r.normal(0, 1e-3, clean.shape)).astype(np.float32)
        far = clean < 1e-6
        hot = np.zeros_like(far)
        hot[r.integers(5, 295, 300), r.integers(5, 295, 300)] = True
        hot &= far
        img[hot] += 0.1
        out, n = K.cosmetic(img, step, 6.0, 6.0)
        assert (np.abs(out - 0.05)[hot] < 0.01).mean() > 0.9
        core = clean > 0.3 * clean.max()
        assert np.abs(out - img)[core].max() < 1e-6


def test_parallel_kernels_are_reproducible():
    r = np.random.default_rng(0)
    a = r.normal(0.1, 0.01, (400, 600)).astype(np.float32)
    a[50:60, 50:60] += 1
    xs, ys = r.uniform(20, 580, 300), r.uniform(20, 380, 300)
    pk = np.rint(ys).astype(int), np.rint(xs).astype(int)
    m = r.random((400, 600)).astype(np.float32)
    calls = (lambda: K.mesh_background(a, 37), lambda: (K.aperture_flux(a, xs, ys, 4.0),), lambda: (K.fit_stars(a, *pk, 8),),
             lambda: K.cosmetic(m, 2, 5.0, 5.0), lambda: (K.clahe(m, 40, 2.0, 256),), lambda: (K.nlm(m[:80, :90], m[:80, :90], 0.7, 3, 1),),
             lambda: (K.warp_lanczos(a[None], identity(a.shape).to_src, np.array([300., 200., 1 / 300]), 400, 600, 0.3),),
             lambda: (integrate([a * k for k in np.linspace(.9, 1.1, 24)], np.ones(24), "esd")[0],))
    for f in calls:
        ref = f()
        for _ in range(4):
            assert all(np.array_equal(p, q, equal_nan=True) for p, q in zip(ref, f()))


def test_warp_preserves_star_flux_without_dark_rings():
    r = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(25, 580, 30), np.arange(25, 380, 30))
    x, y = gx.ravel() + r.uniform(-.5, .5, gx.size), gy.ravel() + r.uniform(-.5, .5, gx.size)
    for fwhm in (2.0, 2.8, 4.0):
        a = (synth.render(x, y, np.full(len(x), 3.0), fwhm, 400, 600) + 0.02).astype(np.float32)
        t = identity(a.shape)
        t.to_src[0, 0] += 0.37
        t.to_src[1, 0] -= 0.41
        w = K.warp_lanczos(a[None], t.to_src, t.norm_ref, 400, 600, 0.3)[0]
        f = K.aperture_flux(w, x - 0.37, y + 0.41, 8.0)
        assert np.abs(f / 3 - 1).max() < 0.01
        assert np.nanmin(w) > 0.02 - 1e-3


def test_raw_exposure_is_read():
    from datetime import datetime
    from types import SimpleNamespace as N
    raw = N(other=N(iso_speed=3200.0, shutter_speed=0.625, timestamp=datetime(2012, 3, 4)))
    assert io._raw_meta(raw) == {"exposure": 0.625, "gain": 3200.0, "date": "2012-03-04T00:00:00"}
    assert io._raw_meta(N()) == {}
