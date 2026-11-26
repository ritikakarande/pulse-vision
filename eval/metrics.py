"""Heart-rate error metrics: MAE, RMSE, MAPE, Pearson r and Bland-Altman limits.

Every function takes predicted and reference BPM arrays of the same shape and uses only
the pairs where both values are finite.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def finite_pairs(pred: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pred, ref)`` restricted to positions where both are finite.

    Raises:
        ValueError: If the shapes differ.
    """
    p, r = np.asarray(pred, dtype=np.float64).ravel(), np.asarray(ref, dtype=np.float64).ravel()
    if p.shape != r.shape:
        raise ValueError(f"pred and ref shapes differ: {p.shape} vs {r.shape}")
    ok = np.isfinite(p) & np.isfinite(r)
    return p[ok], r[ok]


def mae(pred: np.ndarray, ref: np.ndarray) -> float:
    """Mean absolute error in BPM (NaN if no pairs)."""
    p, r = finite_pairs(pred, ref)
    return float(np.mean(np.abs(p - r))) if p.size else float("nan")


def rmse(pred: np.ndarray, ref: np.ndarray) -> float:
    """Root mean squared error in BPM (NaN if no pairs)."""
    p, r = finite_pairs(pred, ref)
    return float(np.sqrt(np.mean((p - r) ** 2))) if p.size else float("nan")


def mape(pred: np.ndarray, ref: np.ndarray) -> float:
    """Mean absolute percentage error, in percent of the reference (NaN if no pairs)."""
    p, r = finite_pairs(pred, ref)
    ok = r != 0
    return float(100.0 * np.mean(np.abs(p[ok] - r[ok]) / np.abs(r[ok]))) if ok.any() else float("nan")


def pearson_r(pred: np.ndarray, ref: np.ndarray) -> float:
    """Pearson correlation. NaN with fewer than 3 pairs or when either side is constant."""
    p, r = finite_pairs(pred, ref)
    if p.size < 3 or np.ptp(p) == 0 or np.ptp(r) == 0:
        return float("nan")
    return float(np.corrcoef(p, r)[0, 1])


def bland_altman(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    """Bland-Altman bias and 95% limits of agreement of ``pred - ref``.

    Returns:
        ``(bias, lower_loa, upper_loa)`` = ``mean(d)``, ``mean(d) ∓ 1.96·std(d)`` (ddof=1).
        All NaN with fewer than 2 pairs.
    """
    p, r = finite_pairs(pred, ref)
    if p.size < 2:
        return float("nan"), float("nan"), float("nan")
    d = p - r
    bias, sd = float(np.mean(d)), float(np.std(d, ddof=1))
    return bias, bias - 1.96 * sd, bias + 1.96 * sd


@dataclass(frozen=True)
class HRMetrics:
    """All metrics for one set of paired estimates (see :func:`compute_metrics`)."""

    n: int
    mae: float
    rmse: float
    mape: float
    pearson_r: float
    bias: float
    loa_low: float
    loa_high: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_metrics(pred: np.ndarray, ref: np.ndarray) -> HRMetrics:
    """MAE, RMSE, MAPE, Pearson r and Bland-Altman limits over the finite pairs."""
    p, r = finite_pairs(pred, ref)
    bias, lo, hi = bland_altman(p, r)
    return HRMetrics(n=int(p.size), mae=mae(p, r), rmse=rmse(p, r), mape=mape(p, r),
                     pearson_r=pearson_r(p, r), bias=bias, loa_low=lo, loa_high=hi)
