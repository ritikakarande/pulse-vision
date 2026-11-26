"""End-to-end rPPG pipeline: mean-RGB trace -> heart rate over time.

:class:`RPPGPipeline` has two entry points that share one per-window core
(:meth:`RPPGPipeline.estimate_window`):

* :meth:`RPPGPipeline.process`: batch, for video files and evaluation. Resamples the
  whole trace once, then slides a ``window_s`` window by ``step_s``.
* :meth:`RPPGPipeline.update`: streaming, for the live demo. Buffers samples and emits
  a reading about every ``step_s`` once ``window_s`` of data has arrived.

Per window: ``rPPG method -> detrend -> bandpass -> Welch peak -> smoother``.
Readings are timestamped at the window's *end*. That suits a live readout, and
evaluation uses the same convention for ground truth.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from rppg.hr_estimator import HREstimate, HRSmoother, estimate_hr
from rppg.methods import get_method
from rppg.signals import HR_BAND, bandpass, detrend, resample_uniform


@dataclass(frozen=True)
class HRReading:
    """One streaming reading.

    Attributes:
        t: Window end time in seconds.
        bpm: Smoothed heart rate.
        bpm_raw: This window's unsmoothed estimate.
        snr_db: This window's SNR (see :func:`rppg.hr_estimator.estimate_hr`).
        accepted: Whether the smoother accepted this window's estimate.
        pulse: This window's filtered pulse signal (for display).
    """

    t: float
    bpm: float
    bpm_raw: float
    snr_db: float
    accepted: bool
    pulse: np.ndarray = field(repr=False)


@dataclass
class HRSeries:
    """Batch result. Window arrays are aligned. Windows that contain an invalid gap are NaN.

    Attributes:
        times: Window end times in seconds, shape ``(W,)``.
        bpm: Smoothed heart rate.
        bpm_raw: Unsmoothed per-window heart rate.
        snr_db: Per-window SNR in dB.
        t_uniform: Uniform time grid of the whole trace (for plotting).
        pulse: Filtered pulse over the whole trace, on ``t_uniform`` (for plotting only;
            the HR estimates use per-window processing).
        valid: Per-sample validity mask on ``t_uniform`` (False inside long face dropouts).
    """

    times: np.ndarray
    bpm: np.ndarray
    bpm_raw: np.ndarray
    snr_db: np.ndarray
    t_uniform: np.ndarray
    pulse: np.ndarray
    valid: np.ndarray

    def __len__(self) -> int:
        return int(self.times.shape[0])

    @classmethod
    def empty(cls) -> "HRSeries":
        e = np.empty(0)
        return cls(e, e, e, e, e, e, np.empty(0, dtype=bool))


class RPPGPipeline:
    """Mean-RGB trace -> heart rate, in batch (:meth:`process`) or streaming (:meth:`update`) mode.

    Args:
        method: ``"pos"``, ``"chrom"`` or ``"green"``.
        fs: Uniform resampling rate in Hz.
        window_s: HR window length in seconds.
        step_s: Time between consecutive HR estimates in seconds.
        band: HR search and filter band in Hz.
        detrend_lambda: Smoothness-priors lambda (see :func:`rppg.signals.detrend`).
        max_gap_s: Longest face dropout bridged by interpolation. Windows containing a
            longer gap produce no estimate.
        smoother_kwargs: Keyword arguments for :class:`rppg.hr_estimator.HRSmoother`.
    """

    def __init__(
        self,
        method: str = "pos",
        fs: float = 30.0,
        window_s: float = 10.0,
        step_s: float = 1.0,
        band: tuple[float, float] = HR_BAND,
        detrend_lambda: float = 100.0,
        max_gap_s: float = 0.5,
        smoother_kwargs: dict | None = None,
    ) -> None:
        self.method_name = method.lower()
        self._method = get_method(method)
        self.fs = fs
        self.window_s = window_s
        self.step_s = step_s
        self.band = band
        self.detrend_lambda = detrend_lambda
        self.max_gap_s = max_gap_s
        self.smoother_kwargs = dict(smoother_kwargs or {})
        self.window_len = int(round(window_s * fs))
        self.step_len = max(int(round(step_s * fs)), 1)
        self.reset()

    # ------------------------------------------------------------------ shared core

    def filter_pulse(self, rgb_uniform: np.ndarray) -> np.ndarray:
        """rPPG method -> detrend -> bandpass on a uniform ``(N, 3)`` trace."""
        pulse = self._method(rgb_uniform, self.fs)
        pulse = detrend(pulse, self.detrend_lambda)
        return bandpass(pulse, self.fs, *self.band)

    def estimate_window(self, rgb_uniform: np.ndarray) -> tuple[HREstimate, np.ndarray]:
        """Estimate HR from one uniform window. Returns ``(estimate, filtered_pulse)``."""
        pulse = self.filter_pulse(rgb_uniform)
        return estimate_hr(pulse, self.fs, self.band), pulse

    # ------------------------------------------------------------------ batch

    def window_starts(self, n_samples: int) -> range:
        """Start indices of the batch windows on a uniform grid of ``n_samples`` points.

        Window ``k`` covers samples ``[start, start + window_len)`` and is timestamped at
        its last sample. Evaluation uses this to put ground truth on the same windows.
        """
        return range(0, n_samples - self.window_len + 1, self.step_len)

    def process(self, t: np.ndarray, rgb: np.ndarray) -> HRSeries:
        """Run the pipeline over a whole trace.

        Args:
            t: Frame timestamps in seconds, shape ``(N,)``.
            rgb: Mean RGB per frame, shape ``(N, 3)``. NaN rows mean "no face".

        Returns:
            An :class:`HRSeries`. It is empty if the trace is shorter than one window.
        """
        try:
            tu, ru, valid = resample_uniform(t, rgb, self.fs, self.max_gap_s)
        except ValueError:
            return HRSeries.empty()
        w = self.window_len
        if tu.shape[0] < w:
            return HRSeries.empty()

        smoother = HRSmoother(**self.smoother_kwargs)
        times, bpm, raw, snr = [], [], [], []
        for start in self.window_starts(tu.shape[0]):
            end = start + w
            times.append(tu[end - 1])
            if not valid[start:end].all():
                bpm.append(np.nan); raw.append(np.nan); snr.append(np.nan)  # noqa: E702
                continue
            est, _ = self.estimate_window(ru[start:end])
            smoothed, _ = smoother.update(est.bpm, est.snr_db)
            bpm.append(smoothed); raw.append(est.bpm); snr.append(est.snr_db)  # noqa: E702

        full_pulse = self.filter_pulse(ru)
        return HRSeries(
            times=np.array(times), bpm=np.array(bpm), bpm_raw=np.array(raw), snr_db=np.array(snr),
            t_uniform=tu, pulse=full_pulse, valid=valid,
        )

    # ------------------------------------------------------------------ streaming

    def reset(self) -> None:
        """Clear the streaming buffer and smoother state."""
        self._buf_t: deque[float] = deque()
        self._buf_rgb: deque[np.ndarray] = deque()
        self._next_emit: float | None = None
        self._smoother = HRSmoother(**self.smoother_kwargs)

    def update(self, t: float, rgb: np.ndarray) -> HRReading | None:
        """Feed one frame's sample. Returns a reading roughly every ``step_s``, else ``None``.

        No reading is produced until ``window_s`` seconds have been buffered, or while the
        latest window contains a face dropout longer than ``max_gap_s``.

        Args:
            t: Timestamp in seconds (non-decreasing across calls).
            rgb: Mean ``[R, G, B]`` for this frame, NaN if no face.
        """
        self._buf_t.append(float(t))
        self._buf_rgb.append(np.asarray(rgb, dtype=np.float64))
        keep_from = t - (self.window_s + 1.0)  # 1 s margin for resampling at the edge
        while self._buf_t and self._buf_t[0] < keep_from:
            self._buf_t.popleft()
            self._buf_rgb.popleft()

        if self._next_emit is None:
            self._next_emit = self._buf_t[0] + self.window_s
        if t < self._next_emit:
            return None
        self._next_emit += self.step_s
        if self._next_emit <= t:  # fell behind (slow frames): don't fire a burst of catch-up readings
            self._next_emit = t + self.step_s

        try:
            tu, ru, valid = resample_uniform(np.array(self._buf_t), np.array(self._buf_rgb), self.fs, self.max_gap_s)
        except ValueError:
            return None
        w = self.window_len
        if tu.shape[0] < w or not valid[-w:].all():
            return None

        est, pulse = self.estimate_window(ru[-w:])
        smoothed, accepted = self._smoother.update(est.bpm, est.snr_db)
        return HRReading(t=float(tu[-1]), bpm=smoothed, bpm_raw=est.bpm, snr_db=est.snr_db,
                         accepted=accepted, pulse=pulse)
