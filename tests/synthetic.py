"""Synthetic mean-RGB skin traces with a known pulse rate, for tests."""

from __future__ import annotations

import numpy as np

#: Skin-tone DC levels (R, G, B) of a spatially averaged face ROI, in 8-bit units.
SKIN_DC = np.array([180.0, 130.0, 100.0])
#: Relative pulsatile strength per channel (blood-volume-pulse signature: strongest in G).
PULSE_SIGNATURE = np.array([0.33, 0.77, 0.53])


def make_rgb_trace(
    bpm: float,
    fs: float = 30.0,
    duration_s: float = 20.0,
    pulse_amp: float = 0.003,
    noise_std: float = 0.05,
    drift: bool = True,
    flicker_hz: float | None = None,
    flicker_amp: float = 0.0,
    jitter: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a ``(t, rgb)`` trace following the skin-reflection model used by POS and CHROM.

    ``rgb(t) = I(t) · SKIN_DC · (1 + pulse_amp · PULSE_SIGNATURE · p(t)) + noise``

    Args:
        bpm: True heart rate.
        fs: Sampling rate in Hz.
        duration_s: Trace length in seconds.
        pulse_amp: Relative pulse amplitude (0.003 is about 0.3%, realistic for a face ROI).
        noise_std: Std of additive Gaussian sensor noise per channel (8-bit units).
        drift: Add slow illumination drift (a linear ramp plus a 0.15 Hz sway).
        flicker_hz: Optional illumination flicker frequency. It modulates all channels
            equally, like a light source would.
        flicker_amp: Relative amplitude of that flicker.
        jitter: Frame-interval jitter as a fraction of ``1/fs`` (for example, 0.3 means
            each interval is uniform in ``[0.7, 1.3]/fs``), like a real webcam.
        seed: RNG seed.

    Returns:
        ``t`` with shape ``(N,)`` and ``rgb`` with shape ``(N, 3)``.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * fs))
    if jitter > 0:
        t = np.concatenate([[0.0], np.cumsum(rng.uniform(1 - jitter, 1 + jitter, n - 1) / fs)])
    else:
        t = np.arange(n) / fs
    f = bpm / 60.0
    # Pulse with a weaker 2nd harmonic, like a real PPG waveform.
    p = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t + 0.5)

    illum = np.ones_like(t)
    if drift:
        illum *= 1.0 + 0.03 * t / duration_s + 0.02 * np.sin(2 * np.pi * 0.15 * t)
    if flicker_hz:
        illum *= 1.0 + flicker_amp * np.sin(2 * np.pi * flicker_hz * t)

    rgb = illum[:, None] * SKIN_DC * (1.0 + pulse_amp * PULSE_SIGNATURE * p[:, None])
    rgb += rng.normal(0.0, noise_std, rgb.shape)
    return t, rgb
