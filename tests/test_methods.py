"""Tests for rppg.methods.

Milestone 3 covers structure and spectral behaviour. BPM-accuracy tests through the HR
estimator come in milestone 4.
"""

from __future__ import annotations

import numpy as np
import pytest

from rppg.methods import METHODS, chrom, get_method, green, pos
from rppg.signals import bandpass
from tests.synthetic import make_rgb_trace

FS = 30.0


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
