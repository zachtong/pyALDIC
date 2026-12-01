"""Deformed image prepared for cubic B-spline sampling.

IC-GN samples the deformed image at sub-pixel positions. Every path does so
with the cubic B-spline interpolant: the Numba kernels evaluate it on
precomputed coefficients (``numba_kernels._bspline_interp``) and the NumPy
fallbacks call ``map_coordinates`` on the same coefficients without its
own prefilter, so both paths return the same values.

The coefficients come from one recursive prefilter of the whole image,
computed once per deformed frame and shared by the local step, every ADMM
subproblem-1 iteration, the second-order stage and seed propagation. It is
exactly what ``map_coordinates(img, ..., order=3, mode="constant")`` does
internally on every call.

Functions that sample the deformed image accept either a raw image array or
a :class:`BSplineImage`; a raw array is prepared on entry. Prepare the image
once yourself when you call such a function many times on the same frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import map_coordinates, spline_filter

SPLINE_ORDER = 3
# Boundary rule of the prefilter and of sampling. Changing it changes the
# coefficients near the image border, and the Numba kernel's agreement with
# map_coordinates relies on both using the same rule.
SPLINE_MODE = "constant"


@dataclass(frozen=True, eq=False)
class BSplineImage:
    """An image and its cubic B-spline coefficients.

    Attributes:
        pixels: The image itself (H, W). The FFT searches correlate pixels.
        coef: Cubic B-spline coefficients (H, W), float64, C-contiguous.
            IC-GN interpolates these.
    """

    pixels: NDArray[np.float64]
    coef: NDArray[np.float64]

    @classmethod
    def from_pixels(cls, img: ArrayLike) -> BSplineImage:
        """Prefilter ``img`` once. The array itself is kept, not copied."""
        pixels = np.asarray(img)
        if pixels.ndim != 2:
            raise ValueError(f"expected a 2-D image, got shape {pixels.shape}")
        coef = spline_filter(pixels, order=SPLINE_ORDER, output=np.float64,
                             mode=SPLINE_MODE)
        return cls(pixels=pixels, coef=np.ascontiguousarray(coef))

    @property
    def shape(self) -> tuple[int, int]:
        return self.coef.shape


def as_bspline_image(img: ArrayLike | BSplineImage) -> BSplineImage:
    """Return ``img`` if it is already prepared, otherwise prepare it."""
    if isinstance(img, BSplineImage):
        return img
    return BSplineImage.from_pixels(img)


def sample_bspline(
    img: BSplineImage, y: ArrayLike, x: ArrayLike,
) -> NDArray[np.float64]:
    """Cubic B-spline values at (y, x); 0 outside the image.

    Identical to ``map_coordinates(img.pixels, [y, x], order=3,
    mode="constant")``, without filtering the whole image again.
    """
    return map_coordinates(
        img.coef, [np.asarray(y), np.asarray(x)],
        order=SPLINE_ORDER, mode=SPLINE_MODE, cval=0.0, prefilter=False,
    )
