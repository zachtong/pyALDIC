"""The deformed image is sampled with the cubic B-spline interpolant.

Every IC-GN path (Numba kernels and NumPy fallbacks) reads the deformed
image through its cubic B-spline coefficients, computed once per image.
The interpolant must equal ``scipy.ndimage.map_coordinates(order=3,
mode="constant")`` and must not carry the sub-pixel bias of the
Catmull-Rom kernel it replaced (about 0.025 px on a 3-4 px speckle).
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import fourier_shift, gaussian_filter, map_coordinates, spline_filter

from al_dic.core.config import dicpara_default
from al_dic.core.data_structures import GridxyROIRange
from al_dic.io.image_ops import compute_image_gradient
from al_dic.solver.bspline_image import BSplineImage, as_bspline_image, sample_bspline
from al_dic.solver.local_icgn import local_icgn_precompute, local_icgn_solve_subset
from al_dic.solver.numba_kernels import _bspline_interp, _bspline_weight


def _speckle(h: int, w: int, sigma: float = 1.0, seed: int = 3) -> np.ndarray:
    """Periodic speckle (wrap-filtered), grey levels 20..235."""
    rng = np.random.default_rng(seed)
    f = gaussian_filter(rng.standard_normal((h, w)), sigma, mode="wrap")
    f = (f - f.min()) / (f.max() - f.min())
    return 20.0 + 215.0 * f


def _reference_values(img: np.ndarray, ys, xs) -> np.ndarray:
    return map_coordinates(img, [np.asarray(ys), np.asarray(xs)], order=3, mode="constant")


# ---------------------------------------------------------------------------
# Basis function
# ---------------------------------------------------------------------------

class TestBSplineWeight:
    def test_knot_values(self):
        assert _bspline_weight(0.0) == pytest.approx(2.0 / 3.0, abs=1e-15)
        assert _bspline_weight(1.0) == pytest.approx(1.0 / 6.0, abs=1e-15)
        assert _bspline_weight(2.0) == 0.0
        assert _bspline_weight(2.5) == 0.0

    @pytest.mark.parametrize("t", [0.0, 0.1, 0.37, 0.5, 0.99, 1.3, 1.9])
    def test_symmetric(self, t):
        assert _bspline_weight(t) == pytest.approx(_bspline_weight(-t), abs=1e-15)

    @pytest.mark.parametrize("frac", np.linspace(0.0, 0.999, 11))
    def test_partition_of_unity(self, frac):
        total = sum(_bspline_weight(frac - k) for k in range(-1, 3))
        assert total == pytest.approx(1.0, abs=1e-14)


# ---------------------------------------------------------------------------
# Numba interpolation == map_coordinates(order=3)
# ---------------------------------------------------------------------------

class TestBSplineInterp:
    @pytest.mark.parametrize("shape", [(64, 64), (48, 71)])
    def test_matches_map_coordinates(self, shape):
        h, w = shape
        img = _speckle(h, w)
        coef = BSplineImage.from_pixels(img).coef
        rng = np.random.default_rng(0)
        ys = np.concatenate([rng.uniform(1.0, h - 2.0, 400), [1.0, 1.0, h - 2.0, 7.0, 20.0]])
        xs = np.concatenate([rng.uniform(1.0, w - 2.0, 400), [1.0, w - 2.0, 1.0, 9.0, 33.0]])
        got = np.array([_bspline_interp(coef, y, x, h, w) for y, x in zip(ys, xs)])
        np.testing.assert_allclose(got, _reference_values(img, ys, xs), rtol=0, atol=1e-9)

    def test_reproduces_pixels_at_integer_positions(self):
        img = _speckle(40, 40)
        coef = BSplineImage.from_pixels(img).coef
        for y, x in [(5, 5), (12, 30), (38, 1), (1, 38)]:
            assert _bspline_interp(coef, float(y), float(x), 40, 40) == pytest.approx(
                img[y, x], abs=1e-9)

    def test_out_of_bounds_returns_zero(self):
        img = _speckle(64, 64)
        coef = BSplineImage.from_pixels(img).coef
        for y, x in [(-1.0, 30.0), (30.0, -1.0), (0.5, 30.0), (30.0, 62.5), (62.01, 10.0)]:
            assert _bspline_interp(coef, y, x, 64, 64) == 0.0


# ---------------------------------------------------------------------------
# BSplineImage
# ---------------------------------------------------------------------------

class TestBSplineImage:
    def test_coefficients_are_scipy_prefilter(self):
        img = _speckle(50, 60)
        bimg = BSplineImage.from_pixels(img)
        expected = spline_filter(img, order=3, output=np.float64, mode="constant")
        np.testing.assert_array_equal(bimg.coef, expected)
        assert bimg.coef.flags.c_contiguous
        assert bimg.pixels is img
        assert bimg.shape == (50, 60)

    def test_as_bspline_image_passes_prepared_image_through(self):
        bimg = BSplineImage.from_pixels(_speckle(32, 32))
        assert as_bspline_image(bimg) is bimg

    def test_as_bspline_image_prepares_raw_array(self):
        img = _speckle(32, 32)
        bimg = as_bspline_image(img)
        assert isinstance(bimg, BSplineImage)
        np.testing.assert_array_equal(bimg.coef, BSplineImage.from_pixels(img).coef)

    @pytest.mark.parametrize("bad", [np.zeros(5), np.zeros((2, 3, 4))])
    def test_rejects_non_2d(self, bad):
        with pytest.raises(ValueError, match="2-D"):
            BSplineImage.from_pixels(bad)

    def test_sample_matches_map_coordinates_with_prefilter(self):
        img = _speckle(64, 64)
        rng = np.random.default_rng(1)
        ys, xs = rng.uniform(1, 62, 300), rng.uniform(1, 62, 300)
        got = sample_bspline(BSplineImage.from_pixels(img), ys, xs)
        np.testing.assert_allclose(got, _reference_values(img, ys, xs), rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# Effect on IC-GN: no interpolation bias
# ---------------------------------------------------------------------------

SIZE = 256


def _translation_setup():
    f = _speckle(SIZE, SIZE, sigma=1.0, seed=1)
    lo, hi = 48, SIZE - 48
    xs = np.arange(lo, hi + 1, 16, dtype=np.float64)
    xx, yy = np.meshgrid(xs, xs)
    coords = np.column_stack([xx.ravel(), yy.ravel()])
    para = dicpara_default(img_size=f.shape, winsize=30, winstepsize=16,
                           gridxy_roi_range=GridxyROIRange(gridx=(lo, hi), gridy=(lo, hi)),
                           icgn_max_iter=100, tol=1e-4)
    df = compute_image_gradient(f, np.ones_like(f), img_raw=f)
    return f, coords, local_icgn_precompute(coords, df, f, para)


def _shifted(f: np.ndarray, s: float) -> np.ndarray:
    return np.real(np.fft.ifftn(fourier_shift(np.fft.fftn(f), (0.0, s))))


def test_translation_bias_is_small():
    """Sub-pixel translations are recovered without systematic error.

    On this speckle (Gaussian sigma 1 px) the Catmull-Rom kernel gave a
    peak mean bias of about 0.025 px; the cubic B-spline stays below 0.012.
    """
    f, coords, ctx = _translation_setup()
    biases = []
    for s in np.arange(0.1, 1.0, 0.1):
        U, _, it = local_icgn_solve_subset(ctx, None, np.zeros((len(coords), 2)),
                                           _shifted(f, s), 1e-4)
        assert np.all(it <= ctx.max_iter)
        biases.append(np.mean(U[:, 0]) - s)
    assert np.max(np.abs(biases)) < 0.012, biases


def test_raw_and_prepared_deformed_image_give_identical_results():
    """Callers may pass the raw deformed image (prefiltered on entry)."""
    f, coords, ctx = _translation_setup()
    g = _shifted(f, 0.37)
    U0 = np.zeros((len(coords), 2))
    a = local_icgn_solve_subset(ctx, None, U0, g, 1e-4)
    b = local_icgn_solve_subset(ctx, None, U0, BSplineImage.from_pixels(g), 1e-4)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
