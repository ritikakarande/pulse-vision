"""rPPG methods: turn a uniform mean-RGB trace into a 1-D pulse signal.

All methods have the signature ``method(rgb, fs) -> pulse``:

* ``rgb``: ``(N, 3)`` array of spatially averaged R, G, B, uniformly sampled at ``fs``
  (see :func:`rppg.signals.resample_uniform`). Must be finite and positive.
* returns: ``(N,)`` float64 pulse signal. Its polarity and scale are arbitrary and differ
  between methods. Downstream code should bandpass it and only use its frequency content.

The camera model shared by POS and CHROM (Wang et al. 2017) is, per channel::

    C(t) = I(t) · (u_c · c0 + u_s · s(t) + u_p · p(t))

where ``I(t)`` is illumination intensity, ``u_c`` the skin tone, ``s(t)`` specular
reflection and ``p(t)`` the pulse. Dividing each channel by its temporal mean
("temporal normalization") removes the skin tone. A projection that is orthogonal to the
normalized skin tone ``[1, 1, 1]`` then cancels intensity changes and keeps the pulse.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import uniform_filter1d

from rppg.signals import HR_BAND, bandpass

RPPGMethod = Callable[[np.ndarray, float], np.ndarray]

_EPS = 1e-12


def _window_len(fs: float, win_s: float) -> int:
    return max(int(np.ceil(win_s * fs)), 2)


def _check_rgb(rgb: np.ndarray, min_len: int) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"rgb must have shape (N, 3), got {rgb.shape}")
    if rgb.shape[0] < min_len:
        raise ValueError(f"need at least {min_len} samples, got {rgb.shape[0]}")
    if not np.all(np.isfinite(rgb)):
        raise ValueError("rgb contains NaN/inf. Resample with rppg.signals.resample_uniform first")
    if np.any(rgb <= 0):
        raise ValueError("rgb must be strictly positive (raw mean pixel intensities)")
    return rgb


def green(rgb: np.ndarray, fs: float) -> np.ndarray:
    """Green-channel baseline (Verkruysse et al., 2008).

    Returns ``G / mean(G) - 1``. Haemoglobin absorbs green light most strongly, so G carries
    the largest pulsatile component. But G also carries every illumination change, so
    this method is the reference that POS and CHROM should beat.

    Args:
        rgb: ``(N, 3)`` uniform mean-RGB trace.
        fs: Sampling rate in Hz (unused; kept for a uniform method signature).
    """
    rgb = _check_rgb(rgb, min_len=2)
    g = rgb[:, 1]
    return g / g.mean() - 1.0


def pos(rgb: np.ndarray, fs: float, win_s: float = 1.6) -> np.ndarray:
    """Plane-Orthogonal-to-Skin (Wang, den Brinker, Stuijk & de Haan, IEEE TBME 2017).

    Algorithm 1 of the paper. For every window of ``l = ceil(win_s·fs)`` samples, slid by
    one sample:

    1. Temporal normalization: ``Cn = C / mean(C)`` (per channel, within the window).
    2. Project onto the plane orthogonal to the skin tone ``[1, 1, 1]``::

           S = P · Cn,   P = [[ 0, 1, -1],
                              [-2, 1,  1]]

       Both rows of ``P`` sum to zero, so intensity changes (along ``[1, 1, 1]``) cancel.
    3. Alpha tuning: ``h = S1 + (σ(S1) / σ(S2)) · S2``. This combines the two projections
       so that the pulse adds up while the residual distortion cancels.
    4. Overlap-add the zero-mean ``h`` into the output.

    Note:
        This version divides the output by the per-sample window count, so the first and
        last ``l - 1`` samples have the same scale as the rest of the signal. The paper
        leaves them ramped; the change doesn't affect the frequency content.

    Args:
        rgb: ``(N, 3)`` uniform mean-RGB trace with ``N >= l``.
        fs: Sampling rate in Hz.
        win_s: Window length in seconds (1.6 s in the paper: about one cardiac cycle).
    """
    l = _window_len(fs, win_s)
    rgb = _check_rgb(rgb, min_len=l)
    n = rgb.shape[0]

    win = sliding_window_view(rgb, l, axis=0)  # (M, 3, l), M = n - l + 1
    cn = win / win.mean(axis=2, keepdims=True)
    s1 = cn[:, 1] - cn[:, 2]  # (M, l)
    s2 = -2.0 * cn[:, 0] + cn[:, 1] + cn[:, 2]
    alpha = s1.std(axis=1, keepdims=True) / (s2.std(axis=1, keepdims=True) + _EPS)
    h = s1 + alpha * s2
    h -= h.mean(axis=1, keepdims=True)

    out = np.zeros(n)
    count = np.zeros(n)
    m = h.shape[0]
    for k in range(l):  # overlap-add: window i covers samples i..i+l-1
        out[k : k + m] += h[:, k]
        count[k : k + m] += 1.0
    return out / count


def chrom(
    rgb: np.ndarray,
    fs: float,
    win_s: float = 1.6,
    band: tuple[float, float] = HR_BAND,
) -> np.ndarray:
    """Chrominance-based rPPG, CHROM (de Haan & Jeanne, IEEE TBME 2013).

    1. Temporal normalization: ``Cn = C / mean(C)``.
    2. Two chrominance signals, built assuming a standardized skin tone under white light::

           X = 3·Rn - 2·Gn
           Y = 1.5·Rn + Gn - 1.5·Bn

    3. Bandpass X and Y to the HR band to get ``Xf`` and ``Yf``.
    4. Per window of ``win_s`` seconds (50% overlap):
       ``S = Xf - α·Yf`` with ``α = σ(Xf) / σ(Yf)``. Specular and intensity changes affect
       X and Y alike, so α-scaled subtraction cancels them while the pulse, which differs
       between X and Y, remains.
    5. Hann-windowed overlap-add.

    Note:
        Implementation choice: the paper normalizes and bandpasses inside each 1.6 s
        window. A 0.7 Hz bandpass is poorly defined on 1.6 s (shorter than one cycle at
        that frequency), so here step 1 uses a centered moving mean of the same length
        and step 3 filters the full signal once. Alpha (step 4) is still estimated per
        window, as in the paper. The overlap-add is normalized by the summed window
        weights, so the output scale is uniform up to the edges.

    Args:
        rgb: ``(N, 3)`` uniform mean-RGB trace with ``N >= ceil(win_s·fs)``.
        fs: Sampling rate in Hz.
        win_s: Window length in seconds for alpha estimation.
        band: Bandpass edges in Hz for step 3.
    """
    l = _window_len(fs, win_s)
    rgb = _check_rgb(rgb, min_len=l)
    n = rgb.shape[0]

    cn = rgb / uniform_filter1d(rgb, size=l, axis=0, mode="nearest")
    x = 3.0 * cn[:, 0] - 2.0 * cn[:, 1]
    y = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
    xf = bandpass(x, fs, *band)
    yf = bandpass(y, fs, *band)

    taper = np.hanning(l + 2)[1:-1]  # no zero end-points, so every sample has weight > 0
    step = max(l // 2, 1)
    starts = list(range(0, n - l + 1, step))
    if starts[-1] != n - l:
        starts.append(n - l)  # make sure the tail is covered

    out = np.zeros(n)
    weight = np.zeros(n)
    for s in starts:
        xw, yw = xf[s : s + l], yf[s : s + l]
        alpha = xw.std() / (yw.std() + _EPS)
        sw = xw - alpha * yw
        out[s : s + l] += (sw - sw.mean()) * taper
        weight[s : s + l] += taper
    return out / weight


METHODS: dict[str, RPPGMethod] = {"pos": pos, "chrom": chrom, "green": green}


def get_method(name: str) -> RPPGMethod:
    """Look up an rPPG method by name: ``"pos"``, ``"chrom"`` or ``"green"``."""
    try:
        return METHODS[name.lower()]
    except KeyError:
        raise ValueError(f"unknown method {name!r}; choose from {sorted(METHODS)}") from None
