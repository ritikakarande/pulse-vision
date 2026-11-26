"""Tests for eval.ubfc: dataset layout, ground-truth parsing, reference HR and window pairing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from eval.ubfc import find_subjects, load_ground_truth, match_windows, reference_hr
from rppg.pipeline import RPPGPipeline
from tests.synthetic import make_rgb_trace


def write_gt(path: Path, ppg: np.ndarray, hr: np.ndarray, t: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join("  ".join(f"{v:.7e}" for v in row) for row in (ppg, hr, t)) + "\n")
    return path


def make_ppg(bpm: float, duration_s: float = 30.0, fs: float = 29.5, jitter_s: float = 0.0,
             seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A PPG-like waveform (fundamental + 2nd harmonic + drift + noise) on jittered frame times."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_s * fs)) / fs
    t = np.sort(t + rng.uniform(-jitter_s, jitter_s, t.size)) if jitter_s else t
    f = bpm / 60.0
    ppg = (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t + 0.8)
           + 0.5 * np.sin(2 * np.pi * 0.05 * t) + 0.1 * rng.standard_normal(t.size))
    return t, ppg


def test_find_subjects_layout_and_filter(tmp_path: Path) -> None:
    base = tmp_path / "UBFC" / "DATASET_2"
    for n in (10, 2, 1):
        (base / f"subject{n}").mkdir(parents=True)
        (base / f"subject{n}" / "vid.avi").write_bytes(b"x")
        (base / f"subject{n}" / "ground_truth.txt").write_text("0\n0\n0\n")
    (base / "subject5").mkdir()  # incomplete download: skipped
    (base / "subject5" / "vid.avi").write_bytes(b"x")
    (base / "notes").mkdir()

    subs = find_subjects(tmp_path / "UBFC")  # parent of DATASET_2
    assert [s.name for s in subs] == ["subject1", "subject2", "subject10"]  # numeric order
    assert [s.number for s in find_subjects(base, numbers=[10, 1])] == [1, 10]  # DATASET_2 itself
    with pytest.raises(FileNotFoundError):
        find_subjects(base, numbers=[99])
    with pytest.raises(FileNotFoundError):
        find_subjects(tmp_path / "missing")


def test_load_ground_truth(tmp_path: Path) -> None:
    t = 12.5 + np.arange(5) / 30
    p = write_gt(tmp_path / "gt.txt", np.arange(5.0), np.full(5, 72.0), t)
    gt = load_ground_truth(p)
    np.testing.assert_allclose(gt.t, t - 12.5, atol=1e-6)  # made relative
    np.testing.assert_allclose(gt.ppg, np.arange(5.0))
    np.testing.assert_allclose(gt.hr_device, 72.0)

    bad = tmp_path / "bad.txt"
    bad.write_text("1 2 3\n4 5\n0 1 2\n")
    with pytest.raises(ValueError, match="differ"):
        load_ground_truth(bad)
    bad.write_text("1 2 3\n4 5 6\n")
    with pytest.raises(ValueError, match="3 lines"):
        load_ground_truth(bad)


@pytest.mark.parametrize("bpm", [55.0, 75.0, 110.0, 150.0])
def test_reference_hr_recovers_bpm_with_jittered_timestamps(bpm: float) -> None:
    t, ppg = make_ppg(bpm, jitter_s=0.008)
    ref = reference_hr(t, ppg, RPPGPipeline("pos"))
    assert len(ref) >= 19  # about (30 s - 10 s) / 1 s + 1
    assert np.all(np.abs(ref.bpm - bpm) < 1.0)
    np.testing.assert_array_equal(ref.bpm, ref.bpm_raw)
    assert np.all(ref.snr_db > 5)


def test_reference_uses_the_prediction_windows() -> None:
    """Same timestamps -> exactly the same window end times as RPPGPipeline.process."""
    pipe = RPPGPipeline("pos", window_s=8, step_s=0.5)
    t, rgb = make_rgb_trace(80, fs=29.5, duration_s=25)
    ppg = np.sin(2 * np.pi * 80 / 60 * t)
    pred = pipe.process(t, rgb)
    ref = reference_hr(t, ppg, pipe)
    assert len(pred) > 20
    np.testing.assert_allclose(pred.times, ref.times)


def test_reference_hr_gap_and_short_input() -> None:
    t, ppg = make_ppg(70, duration_s=30, fs=30)
    ppg[(t > 14) & (t < 15)] = np.nan  # 1 s dropout > max_gap_s
    ref = reference_hr(t, ppg, RPPGPipeline("pos"))
    bad = np.isnan(ref.bpm)
    assert bad.any() and (~bad).any()
    assert np.all(ref.times[bad] > 14) and np.all(ref.times[bad] - 10 < 15.1)
    assert len(reference_hr(t[:100], ppg[:100], RPPGPipeline("pos"))) == 0  # shorter than a window


def test_match_windows() -> None:
    ref = np.arange(10.0, 20.0)
    pred = np.array([10.01, 12.0, 15.49, 25.0])
    pi, ri = match_windows(pred, ref, tol_s=0.1)
    np.testing.assert_array_equal(pi, [0, 1])
    np.testing.assert_array_equal(ri, [0, 2])
    pi, ri = match_windows(pred, ref, tol_s=0.5)
    np.testing.assert_array_equal(ri, [0, 2, 5])
    assert match_windows(np.array([]), ref, 0.5)[0].size == 0
