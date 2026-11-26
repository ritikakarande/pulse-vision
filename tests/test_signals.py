"""Tests for rppg.signals."""

from __future__ import annotations

import numpy as np
import pytest

from rppg.signals import bandpass, detrend, resample_uniform, zscore

FS = 30.0


def tone(f: float, duration_s: float = 60.0, fs: float = FS) -> np.ndarray:
    t = np.arange(int(duration_s * fs)) / fs
    return np.sin(2 * np.pi * f * t)


def gain_db(f: float) -> float:
    """Steady-state gain of the default bandpass at frequency f (edges excluded)."""
    x = tone(f)
    y = bandpass(x, FS)
    mid = slice(len(x) // 4, 3 * len(x) // 4)
    return 20 * np.log10(np.std(y[mid]) / np.std(x[mid]))


# ---------------------------------------------------------------- bandpass


@pytest.mark.parametrize("f", [0.2, 8.0])
def test_bandpass_attenuates_out_of_band(f: float) -> None:
    assert gain_db(f) < -20.0


@pytest.mark.parametrize("f", [1.0, 1.5, 2.5])
def test_bandpass_passes_in_band(f: float) -> None:
    assert abs(gain_db(f)) < 1.0


def test_bandpass_zero_phase_and_multichannel() -> None:
    x = tone(1.5)
    y = bandpass(np.column_stack([x, 2 * x, -x]), FS)
    assert y.shape == (len(x), 3)
    mid = slice(len(x) // 4, 3 * len(x) // 4)
    assert np.corrcoef(x[mid], y[mid, 0])[0, 1] > 0.999  # no phase lag
    np.testing.assert_allclose(y[:, 1], 2 * y[:, 0], atol=1e-9)


def test_bandpass_short_input_does_not_raise() -> None:
    y = bandpass(tone(1.5, duration_s=2.0), FS)
    assert np.all(np.isfinite(y))


def test_bandpass_rejects_bad_band() -> None:
    with pytest.raises(ValueError):
        bandpass(tone(1.0), fs=6.0, low=0.7, high=4.0)  # high >= Nyquist


# ---------------------------------------------------------------- resample_uniform


def test_resample_uniform_reconstructs_jittered_signal() -> None:
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.025, 0.042, size=600))  # ~24–40 fps webcam jitter
    x = np.column_stack([np.sin(2 * np.pi * 1.2 * t), np.cos(2 * np.pi * 1.2 * t), t])
    tu, xu, valid = resample_uniform(t, x, fs=FS)

    np.testing.assert_allclose(np.diff(tu), 1 / FS, atol=1e-9)
    assert tu[0] == t[0] and tu[-1] <= t[-1]
    assert valid.all()
    expected = np.column_stack([np.sin(2 * np.pi * 1.2 * tu), np.cos(2 * np.pi * 1.2 * tu), tu])
    assert np.max(np.abs(xu - expected)) < 0.02


def test_resample_uniform_short_gaps_bridged_long_gaps_flagged() -> None:
    t = np.arange(300) / FS  # 10 s
    x = np.ones((300, 3))
    x[60:69] = np.nan  # 0.3 s gap  -> bridged
    x[150:195] = np.nan  # 1.5 s gap -> invalid
    tu, xu, valid = resample_uniform(t, x, fs=FS, max_gap_s=0.5)

    assert np.all(np.isfinite(xu))
    assert valid[(tu > 2.0) & (tu < 2.3)].all()
    assert not valid[(tu > 5.05) & (tu < 6.45)].any()
    assert valid[tu < 4.9].all() and valid[tu > 6.6].all()


def test_resample_uniform_handles_unsorted_duplicates_and_1d() -> None:
    t = np.array([0.0, 0.1, 0.1, 0.05, 0.2])
    x = np.array([0.0, 1.0, 99.0, 0.5, 2.0])
    tu, xu, valid = resample_uniform(t, x, fs=20.0)
    assert xu.ndim == 1
    np.testing.assert_allclose(tu, [0.0, 0.05, 0.1, 0.15, 0.2])
    np.testing.assert_allclose(xu, [0.0, 0.5, 1.0, 1.5, 2.0])  # first duplicate kept


def test_resample_uniform_needs_two_valid_samples() -> None:
    with pytest.raises(ValueError):
        resample_uniform(np.array([0.0, 0.1]), np.array([1.0, np.nan]))


# ---------------------------------------------------------------- detrend / zscore


def test_detrend_removes_trend_keeps_pulse() -> None:
    t = np.arange(int(20 * FS)) / FS
    pulse = np.sin(2 * np.pi * 1.2 * t)
    trend = 50 + 3 * t + 0.4 * t**2
    out = detrend(pulse + trend, lam=100)
    mid = slice(len(t) // 5, 4 * len(t) // 5)
    assert abs(out[mid].mean()) < 0.1
    assert np.corrcoef(out[mid], pulse[mid])[0, 1] > 0.99
    assert 0.9 < np.std(out[mid]) / np.std(pulse[mid]) < 1.05


def test_detrend_multichannel_matches_per_channel() -> None:
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(size=(200, 3)), axis=0)
    both = detrend(x)
    for c in range(3):
        np.testing.assert_allclose(both[:, c], detrend(x[:, c]), atol=1e-9)


def test_zscore() -> None:
    x = np.column_stack([np.arange(10.0), 5 + 3 * np.arange(10.0)])
    z = zscore(x)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(axis=0), 1, atol=1e-12)
