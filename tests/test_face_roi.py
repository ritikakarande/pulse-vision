"""Tests for rppg.face_roi: pure ROI helpers plus a MediaPipe smoke test."""

from __future__ import annotations

import numpy as np
import pytest

from rppg.face_roi import (
    DEFAULT_MODEL_PATH,
    LEFT_CHEEK,
    RIGHT_CHEEK,
    ROI_LANDMARKS,
    landmarks_to_polygons,
    masked_mean_rgb,
    roi_mask,
)


def square(x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.int32)


def test_roi_indices_are_valid_mesh_indices() -> None:
    for name, idx in ROI_LANDMARKS.items():
        assert len(idx) >= 3, name
        assert len(set(idx)) == len(idx), f"duplicate index in {name}"
        assert all(0 <= i < 468 for i in idx), name
    assert len(LEFT_CHEEK) == len(RIGHT_CHEEK)


def test_landmarks_to_polygons_shapes_and_rounding() -> None:
    lms = np.arange(478 * 2, dtype=float).reshape(478, 2) + 0.4
    polys = landmarks_to_polygons(lms)
    assert set(polys) == set(ROI_LANDMARKS)
    for name, poly in polys.items():
        assert poly.dtype == np.int32 and poly.shape == (len(ROI_LANDMARKS[name]), 2)
        np.testing.assert_array_equal(poly, np.round(lms[list(ROI_LANDMARKS[name])]))


def test_roi_mask_union() -> None:
    mask = roi_mask((20, 20), {"a": square(0, 0, 4, 4), "b": square(10, 10, 14, 14)})
    assert mask.dtype == bool
    assert mask[2, 2] and mask[12, 12] and not mask[7, 7]
    assert mask.sum() == 2 * 25  # fillPoly includes boundary pixels: 5x5 each


def test_masked_mean_rgb_returns_rgb_order() -> None:
    frame = np.zeros((50, 50, 3), np.uint8)
    frame[10:30, 10:30] = (40, 120, 200)  # BGR
    rgb, n = masked_mean_rgb(frame, {"roi": square(12, 12, 27, 27)})
    np.testing.assert_allclose(rgb, [200, 120, 40])
    assert n == 16 * 16


def test_masked_mean_rgb_excludes_dark_and_saturated_pixels() -> None:
    frame = np.full((40, 40, 3), (60, 100, 150), np.uint8)
    frame[0:20, 0:10] = 5  # shadow
    frame[0:20, 10:20] = (100, 255, 255)  # specular
    rgb, n = masked_mean_rgb(frame, {"roi": square(0, 0, 39, 19)})
    np.testing.assert_allclose(rgb, [150, 100, 60])
    assert n == 20 * 20


def test_masked_mean_rgb_clips_to_frame_and_handles_empty() -> None:
    frame = np.full((30, 30, 3), 100, np.uint8)
    rgb, n = masked_mean_rgb(frame, {"roi": square(-10, -10, 9, 9)})
    np.testing.assert_allclose(rgb, [100, 100, 100])
    assert n == 100

    rgb, n = masked_mean_rgb(frame, {})
    assert n == 0 and np.isnan(rgb).all()

    rgb, n = masked_mean_rgb(frame, {"roi": square(100, 100, 120, 120)})  # fully outside
    assert n == 0 and np.isnan(rgb).all()

    rgb, n = masked_mean_rgb(np.zeros((30, 30, 3), np.uint8), {"roi": square(0, 0, 29, 29)})
    assert n == 0 and np.isnan(rgb).all()  # everything too dark


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="run scripts/download_models.py first")
def test_extractor_no_face_and_repeated_timestamps() -> None:
    from rppg.face_roi import FaceRoiExtractor

    blank = np.full((240, 320, 3), 128, np.uint8)
    with FaceRoiExtractor() as ex:
        for t in (0.0, 0.0, 0.0001, 0.033):  # duplicate/sub-ms timestamps must not raise
            s = ex.process(blank, t)
            assert not s.face_found and s.n_pixels == 0
            assert np.isnan(s.rgb).all() and s.polygons == {} and s.landmarks_xy is None


def test_missing_model_gives_helpful_error(tmp_path) -> None:
    from rppg.face_roi import FaceRoiExtractor

    with pytest.raises(FileNotFoundError, match="download_models"):
        FaceRoiExtractor(model_path=tmp_path / "nope.task")
