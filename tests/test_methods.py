"""Tests for rppg.methods: BPM accuracy through the full pipeline, plus structure and spectra."""

from __future__ import annotations

import numpy as np
import pytest

from rppg.methods import METHODS, chrom, get_method, green, pos
from rppg.pipeline import RPPGPipeline
from rppg.signals import bandpass
from tests.synthetic import make_rgb_trace

FS = 30.0
BPM_TOLERANCE = {"pos": 2.0, "chrom": 2.0, "green": 3.0}


# ---------------------------------------------------------------- BPM accuracy (milestone 4)


@pytest.mark.parametrize("name", sorted(METHODS))
@pytest.mark.parametrize("bpm", [60, 75, 100, 140])
def test_pipeline_recovers_known_bpm(name: str, bpm: float) -> None:
    """Every 10 s window of a 30 s synthetic trace (with drift and noise) is within tolerance."""
    t, rgb = make_rgb_trace(bpm, duration_s=30, seed=bpm)
    series = RPPGPipeline(name).process(t, rgb)
    assert len(series) == 21  # windows ending at 10, 11, ..., 30 s
    assert np.all(np.abs(series.bpm - bpm) <= BPM_TOLERANCE[name]), series.bpm
    assert np.all(np.abs(series.bpm_raw - bpm) <= BPM_TOLERANCE[name]), series.bpm_raw


@pytest.mark.parametrize("name", ["pos", "chrom"])
@pytest.mark.parametrize("bpm", [60, 75, 100, 140])
def test_pipeline_webcam_like_conditions(name: str, bpm: float) -> None:
    """Jittered frame times, short face dropouts and an in-band light flicker, all at once."""
    t, rgb = make_rgb_trace(bpm, duration_s=30, jitter=0.3, flicker_hz=2.2, flicker_amp=0.006, seed=7)
    rng = np.random.default_rng(bpm)
    for start in rng.choice(len(t) - 10, size=4, replace=False):
        rgb[start : start + 8] = np.nan  # ~0.27 s dropouts: bridged by interpolation
    series = RPPGPipeline(name).process(t, rgb)
    assert len(series) >= 20 and np.all(np.isfinite(series.bpm))
    assert np.all(np.abs(series.bpm - bpm) <= BPM_TOLERANCE[name]), series.bpm


# ---------------------------------------------------------------- structure and spectra


def dominant_bpm(x: np.ndarray, fs: float = FS) -> float:
    """Frequency (in BPM) of the largest spectral peak in 0.7–4 Hz, zero-padded FFT."""
    y = bandpass(x, fs)
    n_fft = 1 << 15
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1 / fs)
    band = (freqs >= 0.7) & (freqs <= 4.0)
    return 60.0 * freqs[band][np.argmax(spec[band])]


@pytest.mark.parametrize("name", sorted(METHODS))
def test_output_shape_and_finite(name: str) -> None:
    _, rgb = make_rgb_trace(72, duration_s=10)
    out = get_method(name)(rgb, FS)
    assert out.shape == (rgb.shape[0],) and out.dtype == np.float64
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("name", sorted(METHODS))
@pytest.mark.parametrize("bpm", [55, 72, 110, 150])
def test_clean_signal_dominant_frequency(name: str, bpm: float) -> None:
    _, rgb = make_rgb_trace(bpm, duration_s=20)
    assert abs(dominant_bpm(get_method(name)(rgb, FS)) - bpm) < 1.5


@pytest.mark.parametrize("method", [pos, chrom])
def test_pos_chrom_reject_in_band_illumination_flicker(method) -> None:
    # A 2.5 Hz (150 BPM) light flicker, 3x stronger than the 72 BPM pulse, hits all channels
    # equally. POS and CHROM project it out; plain green can't.
    _, rgb = make_rgb_trace(72, duration_s=20, flicker_hz=2.5, flicker_amp=0.009)
    assert abs(dominant_bpm(method(rgb, FS)) - 72) < 1.5


def test_flicker_scenario_really_fools_green() -> None:
    """Guards the test above: if green also passed, the scenario would prove nothing."""
    _, rgb = make_rgb_trace(72, duration_s=20, flicker_hz=2.5, flicker_amp=0.009)
    assert abs(dominant_bpm(green(rgb, FS)) - 150) < 1.5


def test_intensity_scale_invariance() -> None:
    _, rgb = make_rgb_trace(80, duration_s=10, noise_std=0.0)
    for m in (pos, chrom, green):
        np.testing.assert_allclose(m(rgb * 1.7, FS), m(rgb, FS), atol=1e-9)


@pytest.mark.parametrize("method", [pos, chrom])
def test_short_input_raises(method) -> None:
    _, rgb = make_rgb_trace(72, duration_s=1.0)  # 30 samples < 48-sample window
    with pytest.raises(ValueError, match="at least"):
        method(rgb, FS)


@pytest.mark.parametrize("bad", ["nan", "shape", "nonpositive"])
def test_invalid_input_raises(bad: str) -> None:
    _, rgb = make_rgb_trace(72, duration_s=5)
    if bad == "nan":
        rgb[10, 1] = np.nan
    elif bad == "shape":
        rgb = rgb[:, :2]
    else:
        rgb[0, 0] = 0.0
    for m in (pos, chrom, green):
        with pytest.raises(ValueError):
            m(rgb, FS)


def test_get_method() -> None:
    assert get_method("POS") is pos
    with pytest.raises(ValueError, match="unknown method"):
        get_method("ica")
