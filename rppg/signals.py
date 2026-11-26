"""Signal utilities for rPPG: uniform resampling, detrending, normalization, bandpass.

Every function here is pure and works on numpy arrays. Arrays are time-major: shape
``(N,)`` or ``(N, C)``, with operations applied along axis 0.
"""

from __future__ import annotations

import numpy as np
from scipy import signal, sparse
from scipy.sparse.linalg import spsolve

#: Default heart-rate band in Hz (42–240 BPM).
HR_BAND: tuple[float, float] = (0.7, 4.0)


def resample_uniform(
    t: np.ndarray,
    x: np.ndarray,
    fs: float = 30.0,
    max_gap_s: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample an irregularly sampled signal with NaN dropouts onto a uniform grid.

    Webcam frame times jitter and frames without a face come out as NaN. This function
    drops NaN samples, linearly interpolates the rest onto a grid with spacing ``1/fs``
    (starting at the first valid timestamp), and flags grid points that fall inside a
    gap longer than ``max_gap_s``.

    Args:
        t: Sample times in seconds, shape ``(N,)``. Need not be sorted. For duplicate
            times, only the first sample is kept.
        x: Samples, shape ``(N,)`` or ``(N, C)``. Rows containing any NaN are dropped.
        fs: Output sampling rate in Hz.
        max_gap_s: Longest gap between valid samples that may be bridged by interpolation.

    Returns:
        ``(t_uniform, x_uniform, valid)``. ``x_uniform`` is finite everywhere: long gaps are
        still linearly interpolated so that filters can run. ``valid`` is a boolean ``(M,)``
        mask that is False inside long gaps. Downstream code should ignore windows that
        contain invalid samples.

    Raises:
        ValueError: If fewer than two valid samples are available.
    """
    t = np.asarray(t, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    x2 = x[:, None] if squeeze else x
    if t.shape[0] != x2.shape[0]:
        raise ValueError(f"t has {t.shape[0]} samples but x has {x2.shape[0]}")

    ok = np.isfinite(t) & np.all(np.isfinite(x2), axis=1)
    tv, xv = t[ok], x2[ok]
    tv, first = np.unique(tv, return_index=True)  # sorts and de-duplicates
    xv = xv[first]
    if tv.size < 2:
        raise ValueError("need at least two valid (non-NaN) samples to resample")

    n_out = int(np.floor((tv[-1] - tv[0]) * fs + 1e-9)) + 1
    tu = tv[0] + np.arange(n_out) / fs
    xu = np.column_stack([np.interp(tu, tv, xv[:, c]) for c in range(xv.shape[1])])

    # A grid point is invalid if the gap between the valid samples on either side is too long.
    j = np.clip(np.searchsorted(tv, tu, side="right"), 1, tv.size - 1)
    gap = tv[j] - tv[j - 1]
    on_sample = np.isclose(tu, tv[j - 1]) | np.isclose(tu, tv[j])
    valid = (gap <= max_gap_s) | on_sample

    return tu, (xu[:, 0] if squeeze else xu), valid


def detrend(x: np.ndarray, lam: float = 100.0) -> np.ndarray:
    """Remove slow trends with the smoothness-priors method (Tarvainen et al., 2002).

    Computes ``x_stat = (I - (I + lam^2 D2^T D2)^-1) x``, where ``D2`` is the
    second-difference operator. This acts as a high-pass filter with no phase shift. Its
    -3 dB cutoff is about ``fs / (2π·sqrt(lam))``: roughly 0.48 Hz for ``lam=100`` at
    30 fps, which is below the 0.7 Hz HR band.

    Args:
        x: Signal, shape ``(N,)`` or ``(N, C)``. Each column is detrended independently.
        lam: Smoothing parameter. Larger values remove only slower trends.

    Returns:
        Detrended signal with the same shape as ``x``.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return x - x.mean(axis=0)
    ones = np.ones(n)
    d2 = sparse.spdiags([ones, -2 * ones, ones], [0, 1, 2], n - 2, n)
    a = (sparse.identity(n) + lam**2 * (d2.T @ d2)).tocsc()
    trend = spsolve(a, x)
    return x - trend.reshape(x.shape)


def zscore(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize to zero mean and unit standard deviation along axis 0."""
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=0)) / (x.std(axis=0) + eps)


def butter_bandpass_sos(
    fs: float, low: float = HR_BAND[0], high: float = HR_BAND[1], order: int = 3
) -> np.ndarray:
    """Design a Butterworth bandpass filter in second-order sections."""
    if not 0 < low < high < fs / 2:
        raise ValueError(f"need 0 < low < high < fs/2, got low={low}, high={high}, fs={fs}")
    return signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")


def bandpass(
    x: np.ndarray,
    fs: float,
    low: float = HR_BAND[0],
    high: float = HR_BAND[1],
    order: int = 3,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass (``sosfiltfilt``) along axis 0.

    Args:
        x: Signal, shape ``(N,)`` or ``(N, C)``.
        fs: Sampling rate in Hz.
        low, high: Passband edges in Hz (default 0.7–4 Hz).
        order: Butterworth order. Forward-backward filtering doubles the effective order.

    Returns:
        Filtered signal with the same shape as ``x``.

    Note:
        The edges are padded by odd reflection for about 3 periods of the low cutoff,
        capped at ``N - 1``. That is far more than scipy's default (about 21 samples),
        which is under half a cycle at 0.7 Hz and leaves visible edge transients in
        10 s windows.
    """
    x = np.asarray(x, dtype=np.float64)
    sos = butter_bandpass_sos(fs, low, high, order)
    padlen = min(int(round(3 * fs / low)), x.shape[0] - 1)
    return signal.sosfiltfilt(sos, x, axis=0, padlen=max(padlen, 0))
