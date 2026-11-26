"""Heart-rate estimation from a pulse signal: Welch PSD peak, SNR, and temporal smoothing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import signal

from rppg.signals import HR_BAND


@dataclass(frozen=True)
class HREstimate:
    """One heart-rate estimate from one window.

    Attributes:
        bpm: Heart rate in beats per minute.
        freq_hz: Peak frequency in Hz (``bpm / 60``).
        snr_db: Signal-to-noise ratio in dB (see :func:`estimate_hr`).
    """

    bpm: float
    freq_hz: float
    snr_db: float


def _parabolic_offset(y_m1: float, y_0: float, y_p1: float) -> float:
    """Sub-bin offset (between -0.5 and 0.5) of a peak's vertex from three samples around it."""
    denom = y_m1 - 2.0 * y_0 + y_p1
    if denom >= 0:  # not a strict local maximum
        return 0.0
    return float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))


def estimate_hr(
    pulse: np.ndarray,
    fs: float,
    band: tuple[float, float] = HR_BAND,
    nfft_min: int = 2048,
    snr_halfwidth_hz: float = 0.1,
) -> HREstimate:
    """Estimate heart rate as the Welch-PSD peak within ``band``.

    The whole input is one Hann-windowed Welch segment, zero-padded to at least
    ``nfft_min`` points (about 0.9 BPM per bin at 30 fps for 2048 points). The peak is
    then refined by parabolic interpolation on the log-PSD, which is very accurate for a
    Hann-windowed sinusoid.

    SNR follows de Haan & Jeanne (2013): power near the fundamental plus power near its
    first harmonic, divided by the rest of the power in ``band``, in dB. The paper uses
    ``±0.1 Hz`` and ``±0.2 Hz``. But a ``T``-second Hann window spreads even a pure tone
    over ``±2/T`` Hz (``±0.2`` Hz for 10 s), so the half-widths here are
    ``max(snr_halfwidth_hz, 2/T)`` and ``max(2·snr_halfwidth_hz, 2/T)``. Otherwise half of
    a clean peak would be counted as noise.

    Args:
        pulse: 1-D pulse signal, ideally already bandpassed. Must have at least 8 samples.
        fs: Sampling rate in Hz.
        band: Frequency range to search, in Hz.
        nfft_min: Minimum FFT length (zero-padding).
        snr_halfwidth_hz: Half-width of the fundamental's band for the SNR.

    Returns:
        An :class:`HREstimate`.
    """
    pulse = np.asarray(pulse, dtype=np.float64)
    n = pulse.shape[0]
    if pulse.ndim != 1 or n < 8:
        raise ValueError(f"pulse must be 1-D with at least 8 samples, got shape {pulse.shape}")
    nfft = max(nfft_min, 1 << int(np.ceil(np.log2(n))))
    freqs, psd = signal.welch(pulse, fs=fs, window="hann", nperseg=n, noverlap=0, nfft=nfft, detrend="constant")

    in_band = (freqs >= band[0]) & (freqs <= band[1])
    idx = np.flatnonzero(in_band)
    k = idx[np.argmax(psd[idx])]

    f_peak = freqs[k]
    if idx[0] < k < idx[-1]:
        logp = np.log(psd[k - 1 : k + 2] + 1e-30)
        f_peak += _parabolic_offset(*logp) * (freqs[1] - freqs[0])

    main_lobe = 2.0 * fs / n  # Hann main-lobe half-width: 2/T Hz
    hw1 = max(snr_halfwidth_hz, main_lobe)
    hw2 = max(2.0 * snr_halfwidth_hz, main_lobe)
    sig = in_band & ((np.abs(freqs - f_peak) <= hw1) | (np.abs(freqs - 2 * f_peak) <= hw2))
    noise = in_band & ~sig
    p_sig, p_noise = psd[sig].sum(), psd[noise].sum()
    snr_db = 10.0 * np.log10((p_sig + 1e-30) / (p_noise + 1e-30))

    return HREstimate(bpm=60.0 * f_peak, freq_hz=float(f_peak), snr_db=float(snr_db))


class HRSmoother:
    """Smooths per-window HR estimates over time.

    Rules, applied to each new estimate:

    1. **Jump rejection:** if the estimate differs from the current smoothed HR by more
       than ``max_jump_bpm`` *and* its SNR is below ``min_snr_db``, it is treated as a
       spurious peak and rejected.
    2. **Escape hatch:** after ``max_consecutive_rejects`` rejections in a row, the next
       estimate is accepted anyway and the history is cleared, so the output follows it
       immediately. Without this, a real fast HR change measured with low SNR would be
       locked out forever.
    3. **Median:** the output is the median of the last ``history`` accepted estimates.
       A single high-SNR outlier is accepted, but with ``history=3`` the median
       absorbs it. A real change shows up after two consistent windows.
    """

    def __init__(
        self,
        history: int = 3,
        max_jump_bpm: float = 15.0,
        min_snr_db: float = 0.0,
        max_consecutive_rejects: int = 3,
    ) -> None:
        self.history = history
        self.max_jump_bpm = max_jump_bpm
        self.min_snr_db = min_snr_db
        self.max_consecutive_rejects = max_consecutive_rejects
        self._accepted: deque[float] = deque(maxlen=history)
        self._rejects = 0

    @property
    def value(self) -> float | None:
        """Current smoothed HR in BPM, or ``None`` before the first estimate."""
        return float(np.median(self._accepted)) if self._accepted else None

    def update(self, bpm: float, snr_db: float) -> tuple[float, bool]:
        """Add one estimate. Returns ``(smoothed_bpm, accepted)``."""
        current = self.value
        is_jump = current is not None and abs(bpm - current) > self.max_jump_bpm
        if is_jump and snr_db < self.min_snr_db:
            if self._rejects < self.max_consecutive_rejects:
                self._rejects += 1
                return current, False  # type: ignore[return-value]
            self._accepted.clear()  # escape hatch: persistent change, drop stale history
        self._rejects = 0
        self._accepted.append(bpm)
        return self.value, True  # type: ignore[return-value]

    def reset(self) -> None:
        """Forget all history."""
        self._accepted.clear()
        self._rejects = 0
