"""Tests for rppg.hr_estimator and rppg.pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from rppg.hr_estimator import HRSmoother, estimate_hr
from rppg.pipeline import RPPGPipeline
from tests.synthetic import make_rgb_trace

FS = 30.0


def sine(f: float, duration_s: float = 10.0, amp: float = 1.0) -> np.ndarray:
    t = np.arange(int(duration_s * FS)) / FS
    return amp * np.sin(2 * np.pi * f * t + 0.3)


# ---------------------------------------------------------------- estimate_hr


@pytest.mark.parametrize("f", [0.83, 1.234, 1.5, 2.71, 3.5])
def test_estimate_hr_sub_bin_accuracy(f: float) -> None:
    est = estimate_hr(sine(f), FS)
    assert abs(est.bpm - 60 * f) < 0.3  # bins are ~0.88 BPM; parabolic refinement does better
    assert est.freq_hz == pytest.approx(est.bpm / 60)


def test_estimate_hr_ignores_out_of_band_peaks() -> None:
    x = sine(0.3, amp=5.0) + sine(1.5) + sine(6.0, amp=5.0)
    assert abs(estimate_hr(x, FS).bpm - 90) < 0.5


def test_snr_high_for_clean_pulse_low_for_noise() -> None:
    rng = np.random.default_rng(0)
    assert estimate_hr(sine(1.2), FS).snr_db > 20
    assert estimate_hr(sine(1.2) + rng.normal(0, 0.3, 300), FS).snr_db > 5
    assert estimate_hr(rng.normal(size=300), FS).snr_db < 0


def test_estimate_hr_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        estimate_hr(np.zeros(5), FS)
    with pytest.raises(ValueError):
        estimate_hr(np.zeros((100, 2)), FS)


# ---------------------------------------------------------------- HRSmoother


def test_smoother_median_of_history() -> None:
    s = HRSmoother(history=3)
    assert s.value is None
    assert s.update(70, 10)[0] == 70
    assert s.update(74, 10)[0] == 72
    assert s.update(72, 10)[0] == 72
    assert s.update(80, 10)[0] == 74  # history is now [74, 72, 80]


def test_smoother_rejects_low_snr_jump() -> None:
    s = HRSmoother(max_jump_bpm=15, min_snr_db=0)
    s.update(72, 5)
    assert s.update(140, -3) == (72, False)
    assert s.update(73, -3) == (72.5, True)  # small changes are fine even at low SNR


def test_smoother_absorbs_single_high_snr_outlier() -> None:
    s = HRSmoother()
    for v in (72, 72, 73):
        s.update(v, 5)
    smoothed, accepted = s.update(144, 8)  # harmonic locked with high SNR
    assert accepted and smoothed == 73  # median of [72, 73, 144]


def test_smoother_follows_real_change_after_two_windows() -> None:
    s = HRSmoother()
    for v in (70, 70, 70):
        s.update(v, 5)
    assert s.update(100, 5)[0] == 70
    assert s.update(101, 5)[0] == 100


def test_smoother_escape_hatch_after_consecutive_rejects() -> None:
    s = HRSmoother(max_jump_bpm=15, min_snr_db=0, max_consecutive_rejects=3)
    s.update(70, 5)
    for _ in range(3):
        assert s.update(110, -2) == (70, False)
    assert s.update(110, -2) == (110, True)  # 4th in a row: accepted, history reset
    assert s.update(111, -2) == (110.5, True)


# ---------------------------------------------------------------- RPPGPipeline


def test_pipeline_short_trace_returns_empty() -> None:
    t, rgb = make_rgb_trace(72, duration_s=5)
    assert len(RPPGPipeline().process(t, rgb)) == 0
    nan = np.full((100, 3), np.nan)
    assert len(RPPGPipeline().process(np.arange(100) / FS, nan)) == 0


def test_pipeline_long_dropout_gives_nan_windows_only_where_overlapping() -> None:
    t, rgb = make_rgb_trace(72, duration_s=40)
    rgb[(t >= 20) & (t < 22)] = np.nan  # 2 s without a face
    s = RPPGPipeline().process(t, rgb)
    # Valid samples bracket the gap at 19.967 s and 22.0 s; a 300-sample window spans 299/FS s.
    starts = s.times - 299 / FS
    overlaps = (starts < 22.0 - 1e-6) & (s.times > 20.0 - 1 / FS + 1e-6)
    assert np.isnan(s.bpm[overlaps]).all()
    assert np.all(np.abs(s.bpm[~overlaps] - 72) < 2)
    assert not s.valid[(s.t_uniform > 20.1) & (s.t_uniform < 21.9)].any()


def test_pipeline_series_fields_are_aligned() -> None:
    t, rgb = make_rgb_trace(90, duration_s=20)
    s = RPPGPipeline("chrom", step_s=0.5).process(t, rgb)
    assert len(s) == 21  # windows ending at 10, 10.5, ..., 20 s
    assert s.times.shape == s.bpm.shape == s.bpm_raw.shape == s.snr_db.shape
    assert s.pulse.shape == s.t_uniform.shape == s.valid.shape
    np.testing.assert_allclose(np.diff(s.times), 0.5, atol=1e-9)
    assert s.times[0] == pytest.approx(10.0 - 1 / FS, abs=1e-9)


def test_streaming_matches_batch() -> None:
    t, rgb = make_rgb_trace(84, duration_s=30, jitter=0.2, seed=3)
    pipe = RPPGPipeline("pos")
    readings = [r for ti, ci in zip(t, rgb) if (r := pipe.update(ti, ci)) is not None]
    batch = pipe.process(t, rgb)

    assert abs(len(readings) - len(batch)) <= 1
    assert readings[0].t == pytest.approx(10.0, abs=0.1)
    gaps = np.diff([r.t for r in readings])
    assert np.all((gaps > 0.9) & (gaps < 1.1))
    for r in readings:
        j = np.argmin(np.abs(batch.times - r.t))
        assert abs(r.bpm - batch.bpm[j]) < 1.0
        assert r.pulse.shape == (pipe.window_len,)


def test_streaming_pauses_during_dropout_then_resumes() -> None:
    t, rgb = make_rgb_trace(72, duration_s=30)
    rgb[(t >= 12) & (t < 14)] = np.nan
    pipe = RPPGPipeline()
    times = [r.t for ti, ci in zip(t, rgb) if (r := pipe.update(ti, ci)) is not None]
    times = np.array(times)
    assert np.any(times < 12)  # reading before the dropout
    assert not np.any((times > 12) & (times < 24))  # no reading while the gap is in the window
    assert np.any(times >= 24)  # resumes once the gap has left the window


def test_streaming_reset_and_bad_method() -> None:
    pipe = RPPGPipeline()
    t, rgb = make_rgb_trace(72, duration_s=12)
    assert any(pipe.update(ti, ci) for ti, ci in zip(t, rgb))
    pipe.reset()
    assert pipe.update(100.0, rgb[0]) is None
    with pytest.raises(ValueError):
        RPPGPipeline("ica")
