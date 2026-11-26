"""Tests for eval.metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eval.metrics import bland_altman, compute_metrics, finite_pairs, mae, mape, pearson_r, rmse


def test_known_values() -> None:
    ref = np.array([60.0, 80.0, 100.0, 120.0])
    pred = np.array([62.0, 78.0, 104.0, 120.0])  # errors +2, -2, +4, 0
    assert mae(pred, ref) == pytest.approx(2.0)
    assert rmse(pred, ref) == pytest.approx(math.sqrt((4 + 4 + 16 + 0) / 4))
    assert mape(pred, ref) == pytest.approx(100 * np.mean([2 / 60, 2 / 80, 4 / 100, 0]))
    assert pearson_r(pred, ref) == pytest.approx(np.corrcoef(pred, ref)[0, 1])
    bias, lo, hi = bland_altman(pred, ref)
    d = pred - ref
    assert bias == pytest.approx(1.0)
    assert hi - bias == pytest.approx(1.96 * np.std(d, ddof=1))
    assert bias - lo == pytest.approx(hi - bias)


def test_perfect_prediction() -> None:
    ref = np.linspace(55, 140, 20)
    m = compute_metrics(ref, ref)
    assert (m.n, m.mae, m.rmse, m.mape, m.bias) == (20, 0.0, 0.0, 0.0, 0.0)
    assert m.pearson_r == pytest.approx(1.0)


def test_nan_pairs_are_dropped() -> None:
    pred = np.array([70.0, np.nan, 90.0, 100.0])
    ref = np.array([72.0, 80.0, np.nan, 98.0])
    p, r = finite_pairs(pred, ref)
    np.testing.assert_array_equal(p, [70.0, 100.0])
    np.testing.assert_array_equal(r, [72.0, 98.0])
    assert compute_metrics(pred, ref).n == 2
    assert mae(pred, ref) == pytest.approx(2.0)


def test_degenerate_inputs_give_nan() -> None:
    empty = np.array([])
    for f in (mae, rmse, mape, pearson_r):
        assert math.isnan(f(empty, empty))
    assert all(math.isnan(v) for v in bland_altman(np.array([70.0]), np.array([71.0])))
    assert math.isnan(pearson_r(np.array([70.0, 70.0, 70.0]), np.array([60.0, 70.0, 80.0])))  # constant pred
    assert math.isnan(pearson_r(np.array([1.0, 2.0]), np.array([1.0, 2.0])))  # too few pairs
    m = compute_metrics(np.full(3, np.nan), np.ones(3))
    assert m.n == 0 and math.isnan(m.mae)


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        mae(np.ones(3), np.ones(4))
