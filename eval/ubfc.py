"""UBFC-rPPG (DATASET_2) loading and ground-truth heart rate.

Expected layout (``root`` may be the dataset folder or its ``DATASET_2`` subfolder)::

    <root>/DATASET_2/subject<N>/vid.avi
    <root>/DATASET_2/subject<N>/ground_truth.txt

``ground_truth.txt`` has three whitespace-separated lines with one value per video frame:
the contact PPG waveform, the device's HR readout, and the frame timestamps in seconds.

Following the dataset authors, ground-truth HR is computed from the PPG waveform, not taken
from line 2. :func:`reference_hr` runs the PPG through the same resampling, detrending,
bandpass, windows and Welch peak as the rPPG prediction, so both are measured the same way.
It applies no temporal smoothing.

Bobbia et al., "Unsupervised skin tissue segmentation for remote photoplethysmography",
Pattern Recognition Letters, 2017.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rppg.hr_estimator import estimate_hr
from rppg.pipeline import HRSeries, RPPGPipeline
from rppg.signals import bandpass, detrend, resample_uniform

_SUBJECT_RE = re.compile(r"^subject(\d+)$")


@dataclass(frozen=True)
class UBFCSubject:
    """One UBFC-rPPG recording.

    Attributes:
        name: Folder name, e.g. ``"subject1"``. Also used as the trace cache name.
        number: Subject number parsed from the folder name.
        video: Path to ``vid.avi``.
        ground_truth: Path to ``ground_truth.txt``.
    """

    name: str
    number: int
    video: Path
    ground_truth: Path


@dataclass(frozen=True)
class GroundTruth:
    """Parsed ``ground_truth.txt``. All arrays have one entry per video frame.

    Attributes:
        t: Frame timestamps in seconds, relative to the first frame.
        ppg: Contact PPG waveform.
        hr_device: The pulse oximeter's own HR readout (line 2). Informational only.
    """

    t: np.ndarray
    ppg: np.ndarray
    hr_device: np.ndarray


def find_subjects(root: str | Path, numbers: list[int] | None = None) -> list[UBFCSubject]:
    """List the complete subject folders under ``root``, sorted by subject number.

    Args:
        root: The UBFC-rPPG folder, or its ``DATASET_2`` subfolder.
        numbers: Keep only these subject numbers. ``None`` keeps all.

    Raises:
        FileNotFoundError: If no ``subject<N>`` folder with both files is found.
    """
    root = Path(root)
    base = root / "DATASET_2" if (root / "DATASET_2").is_dir() else root
    subjects = []
    for d in base.iterdir() if base.is_dir() else []:
        m = _SUBJECT_RE.match(d.name)
        if not (m and d.is_dir()):
            continue
        video, gt = d / "vid.avi", d / "ground_truth.txt"
        if video.is_file() and gt.is_file():
            subjects.append(UBFCSubject(d.name, int(m.group(1)), video, gt))
    subjects.sort(key=lambda s: s.number)
    if numbers is not None:
        wanted = set(numbers)
        subjects = [s for s in subjects if s.number in wanted]
    if not subjects:
        raise FileNotFoundError(f"no UBFC-rPPG subject folders with vid.avi + ground_truth.txt under {base}")
    return subjects


def load_ground_truth(path: str | Path) -> GroundTruth:
    """Parse a DATASET_2 ``ground_truth.txt`` (3 lines: PPG, HR, time in seconds).

    Raises:
        ValueError: If the file doesn't have 3 lines of equal length or the times are invalid.
    """
    lines = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError(f"{path}: expected 3 lines (PPG, HR, time), got {len(lines)}")
    ppg, hr, t = (np.array(ln, dtype=np.float64) for ln in lines[:3])
    if not (ppg.shape == hr.shape == t.shape):
        raise ValueError(f"{path}: line lengths differ ({ppg.size}, {hr.size}, {t.size})")
    if t.size < 2 or not np.all(np.isfinite(t)) or t[-1] <= t[0]:
        raise ValueError(f"{path}: invalid timestamps on line 3")
    return GroundTruth(t=t - t[0], ppg=ppg, hr_device=hr)


def reference_hr(t: np.ndarray, ppg: np.ndarray, pipeline: RPPGPipeline) -> HRSeries:
    """Ground-truth HR from a contact PPG, on the same windows as ``pipeline.process``.

    Uses ``pipeline``'s fs, window/step lengths, band, detrend lambda and gap rule, so a
    prediction and its reference are computed identically except for the rPPG projection
    and the smoother. Window times are window *ends*, as in :meth:`RPPGPipeline.process`.
    ``bpm`` equals ``bpm_raw`` (no smoothing).

    Args:
        t: Sample times in seconds, shape ``(N,)``.
        ppg: PPG waveform, shape ``(N,)``. NaN marks missing samples.
        pipeline: The pipeline whose windowing and filtering to copy.
    """
    try:
        tu, xu, valid = resample_uniform(t, ppg, pipeline.fs, pipeline.max_gap_s)
    except ValueError:
        return HRSeries.empty()
    w = pipeline.window_len
    times, bpm, snr = [], [], []
    for start in pipeline.window_starts(tu.shape[0]):
        end = start + w
        times.append(tu[end - 1])
        if not valid[start:end].all():
            bpm.append(np.nan); snr.append(np.nan)  # noqa: E702
            continue
        pulse = bandpass(detrend(xu[start:end], pipeline.detrend_lambda), pipeline.fs, *pipeline.band)
        est = estimate_hr(pulse, pipeline.fs, pipeline.band)
        bpm.append(est.bpm); snr.append(est.snr_db)  # noqa: E702
    if not times:
        return HRSeries.empty()
    full = bandpass(detrend(xu, pipeline.detrend_lambda), pipeline.fs, *pipeline.band)
    b = np.array(bpm)
    return HRSeries(times=np.array(times), bpm=b, bpm_raw=b.copy(), snr_db=np.array(snr),
                    t_uniform=tu, pulse=full, valid=valid)


def match_windows(pred_times: np.ndarray, ref_times: np.ndarray, tol_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Pair prediction windows with reference windows that end at (nearly) the same time.

    The two grids are identical when the face is found from the first frame. Otherwise
    the prediction grid starts later by a fraction of a sample, so windows are paired by
    nearest end time.

    Returns:
        ``(pred_idx, ref_idx)``: index arrays of matched pairs (each within ``tol_s``).
    """
    pred_times, ref_times = np.asarray(pred_times, float), np.asarray(ref_times, float)
    if pred_times.size == 0 or ref_times.size == 0:
        e = np.empty(0, dtype=int)
        return e, e
    j = np.clip(np.searchsorted(ref_times, pred_times), 1, ref_times.size - 1) if ref_times.size > 1 \
        else np.zeros(pred_times.size, dtype=int)
    if ref_times.size > 1:
        left_closer = np.abs(pred_times - ref_times[j - 1]) <= np.abs(pred_times - ref_times[j])
        j = np.where(left_closer, j - 1, j)
    ok = np.abs(pred_times - ref_times[j]) <= tol_s
    return np.flatnonzero(ok), j[ok]
