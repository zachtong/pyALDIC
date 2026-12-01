"""Per-frame FFT and the periodic FFT reset also apply with an external mesh.

``run_aldic(mesh=...)`` used to skip both, so every frame after the first
started from the previous frame's result, whatever ``init_guess_mode``
said. A specimen moving faster than the IC-GN capture range per frame was
then lost silently. The FFT grid is interpolated onto the external mesh
(the same path a reference switch already used). The first frame keeps a
caller-supplied ``U0``.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import fourier_shift, gaussian_filter

import al_dic.core.pipeline as pipeline_mod
from al_dic.core.config import dicpara_default
from al_dic.core.data_structures import DICMesh, GridxyROIRange
from al_dic.core.pipeline import run_aldic

SIZE = 160
LO, HI = 40, 120
STEP_PX = 6.0          # translation per frame, beyond the IC-GN capture range
N_FRAMES = 4


def _frames() -> list[np.ndarray]:
    rng = np.random.default_rng(5)
    f = gaussian_filter(rng.standard_normal((SIZE, SIZE)), 1.0, mode="wrap")
    f = (f - f.min()) / (f.max() - f.min())
    spec = np.fft.fftn(f)
    return [np.real(np.fft.ifftn(fourier_shift(spec, (0.0, STEP_PX * k))))
            for k in range(N_FRAMES)]


def _mesh(step: int = 12) -> DICMesh:
    """Q4 mesh whose node spacing differs from the FFT lattice (8 px)."""
    xs = np.arange(LO, HI + 1, step, dtype=np.float64)
    xx, yy = np.meshgrid(xs, xs)
    coords = np.column_stack([xx.ravel(), yy.ravel()])
    n = len(xs)
    elems = [[iy * n + ix, iy * n + ix + 1, (iy + 1) * n + ix + 1, (iy + 1) * n + ix,
              -1, -1, -1, -1] for iy in range(n - 1) for ix in range(n - 1)]
    return DICMesh(coordinates_fem=coords, elements_fem=np.asarray(elems, dtype=np.int64))


def _para(**kw):
    return dicpara_default(
        img_size=(SIZE, SIZE), gridxy_roi_range=GridxyROIRange(gridx=(LO, HI), gridy=(LO, HI)),
        winsize=30, winstepsize=8, use_global_step=False, reference_mode="accumulative",
        size_of_fft_search_region=10, **kw)


def _first_frame_u0(mesh: DICMesh) -> np.ndarray:
    u0 = np.zeros(2 * mesh.coordinates_fem.shape[0])
    u0[0::2] = STEP_PX
    return u0


@pytest.fixture
def fft_calls(monkeypatch):
    """Counts FFT initial guesses (one per frame that ran FFT).

    ``init_disp`` turns one finished FFT search into U0; counting
    ``integer_search`` instead would also count auto-expand retries.
    """
    calls = []
    original = pipeline_mod.init_disp

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "init_disp", counting)
    return calls


@pytest.mark.parametrize(
    ("para_kw", "with_u0", "expected"),
    [
        ({"init_guess_mode": "fft"}, True, N_FRAMES - 2),        # frame 1 keeps U0
        ({"init_guess_mode": "fft"}, False, N_FRAMES - 1),
        ({"init_guess_mode": "previous", "fft_reset_interval": 1}, True, N_FRAMES - 2),
        ({"init_guess_mode": "previous", "fft_reset_interval": 2}, True, 1),  # frame 2
        ({"init_guess_mode": "previous"}, True, 0),               # warm start, unchanged
    ],
)
def test_fft_runs_on_the_requested_frames(fft_calls, para_kw, with_u0, expected):
    mesh = _mesh()
    frames = _frames()
    run_aldic(_para(**para_kw), frames, [np.ones((SIZE, SIZE))] * N_FRAMES,
              mesh=mesh, U0=_first_frame_u0(mesh) if with_u0 else None,
              compute_strain=False)
    assert len(fft_calls) == expected


def test_fast_motion_is_tracked_with_external_mesh():
    """6 px per frame: a warm start from the previous frame is 6 px off."""
    mesh = _mesh()
    frames = _frames()
    res = run_aldic(_para(init_guess_mode="fft"), frames, [np.ones((SIZE, SIZE))] * N_FRAMES,
                    mesh=mesh, U0=_first_frame_u0(mesh), compute_strain=False)
    for k in range(1, N_FRAMES):
        U = np.asarray(res.result_disp[k - 1].U_accum).reshape(-1, 2)
        err = np.hypot(U[:, 0] - STEP_PX * k, U[:, 1])
        assert np.nanmedian(err) < 0.05, (k, np.nanmedian(err))
        assert np.mean(err > 0.5) == 0.0, (k, np.mean(err > 0.5))
