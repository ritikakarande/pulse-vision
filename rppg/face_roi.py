"""Face detection and skin-ROI RGB extraction.

Uses the MediaPipe Tasks ``FaceLandmarker`` (VIDEO mode, 478 landmarks) to locate the
face each frame, builds skin polygons over the forehead and both cheeks from fixed
landmark indices, and returns the spatial mean R, G, B over the combined region.

Left/right below are the *subject's* anatomical sides, so on a non-mirrored image
the subject's left cheek appears on the right side of the frame.

The pure helpers (:func:`landmarks_to_polygons`, :func:`roi_mask`,
:func:`masked_mean_rgb`) don't depend on MediaPipe and are unit-tested directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

# --------------------------------------------------------------------------------------
# ROI landmark indices (MediaPipe face mesh topology). Each list is an ordered polygon.
# --------------------------------------------------------------------------------------

#: Forehead: band from the mid-forehead landmark row (top edge) down to the
#: eyebrow-top row (bottom edge). The mesh's top row (103, 67, 109, 10, 338, 297, 332)
#: sits near the hairline, so it is deliberately excluded to avoid hair and bangs.
FOREHEAD: tuple[int, ...] = (104, 69, 108, 151, 337, 299, 333, 334, 296, 336, 9, 107, 66, 105)

#: Subject's right cheek (image-left on a non-mirrored frame): below the eye, lateral
#: to the nose, above the nasolabial fold.
RIGHT_CHEEK: tuple[int, ...] = (116, 117, 118, 119, 100, 126, 209, 36, 205, 187, 123)

#: Subject's left cheek: exact mirror of :data:`RIGHT_CHEEK`.
LEFT_CHEEK: tuple[int, ...] = (345, 346, 347, 348, 329, 355, 429, 266, 425, 411, 352)

ROI_LANDMARKS: dict[str, tuple[int, ...]] = {
    "forehead": FOREHEAD,
    "left_cheek": LEFT_CHEEK,
    "right_cheek": RIGHT_CHEEK,
}

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"

#: Pixels whose brightest channel is below this are treated as shadow / non-skin.
DARK_THRESHOLD = 30
#: Pixels with any channel at or above this are treated as specular / clipped.
SATURATION_THRESHOLD = 250


# --------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------


def landmarks_to_polygons(
    landmarks_xy: np.ndarray,
    regions: Mapping[str, Sequence[int]] = ROI_LANDMARKS,
) -> dict[str, np.ndarray]:
    """Convert pixel-space landmarks to integer polygons, one per ROI.

    Args:
        landmarks_xy: Array of shape ``(L, 2)`` with landmark ``(x, y)`` in pixels.
        regions: Mapping of ROI name to an ordered list of landmark indices.

    Returns:
        Mapping of ROI name to an ``(K, 2)`` ``int32`` polygon suitable for OpenCV.
    """
    return {name: np.round(landmarks_xy[list(idx)]).astype(np.int32) for name, idx in regions.items()}


def roi_mask(shape: tuple[int, int], polygons: Mapping[str, np.ndarray]) -> np.ndarray:
    """Rasterize the union of ``polygons`` into a boolean mask of ``shape`` ``(H, W)``."""
    mask = np.zeros(shape, dtype=np.uint8)
    if polygons:
        cv2.fillPoly(mask, [p.reshape(-1, 1, 2) for p in polygons.values()], 1)
    return mask.astype(bool)


def masked_mean_rgb(
    frame_bgr: np.ndarray,
    polygons: Mapping[str, np.ndarray],
    dark_threshold: int = DARK_THRESHOLD,
    saturation_threshold: int = SATURATION_THRESHOLD,
) -> tuple[np.ndarray, int]:
    """Mean R, G, B over the union of ``polygons``, excluding dark and saturated pixels.

    Only the polygons' bounding box is processed, so cost scales with face size and not
    frame size.

    Args:
        frame_bgr: ``(H, W, 3)`` ``uint8`` image in OpenCV BGR order.
        polygons: ROI polygons in pixel coordinates (see :func:`landmarks_to_polygons`).
        dark_threshold: Exclude pixels whose max channel is below this value.
        saturation_threshold: Exclude pixels with any channel ``>=`` this value.

    Returns:
        ``(rgb, n_pixels)``, where ``rgb`` is a float64 array ``[R, G, B]`` (all NaN if no
        valid pixels) and ``n_pixels`` is the number of pixels averaged.
    """
    nan = np.full(3, np.nan)
    if not polygons:
        return nan, 0

    h, w = frame_bgr.shape[:2]
    pts = np.concatenate(list(polygons.values()), axis=0)
    x0, y0 = np.clip(pts.min(axis=0), 0, [w - 1, h - 1])
    x1, y1 = np.clip(pts.max(axis=0) + 1, 1, [w, h])
    if x1 <= x0 or y1 <= y0:
        return nan, 0

    crop = frame_bgr[y0:y1, x0:x1]
    shifted = {k: p - np.array([x0, y0], dtype=np.int32) for k, p in polygons.items()}
    mask = roi_mask(crop.shape[:2], shifted)
    mask &= crop.max(axis=2) >= dark_threshold
    mask &= crop.max(axis=2) < saturation_threshold

    n = int(mask.sum())
    if n == 0:
        return nan, 0
    mean_bgr = crop[mask].mean(axis=0, dtype=np.float64)
    return mean_bgr[::-1].copy(), n


# --------------------------------------------------------------------------------------
# MediaPipe-backed extractor
# --------------------------------------------------------------------------------------


@dataclass
class RoiSample:
    """Result of processing one frame.

    Attributes:
        t: Timestamp in seconds.
        rgb: Mean ``[R, G, B]`` over the combined skin ROI (NaN when no face was found).
        n_pixels: Number of valid skin pixels averaged (0 when no face was found).
        polygons: ROI polygons in pixel coordinates, for drawing. Empty if no face.
        landmarks_xy: All face landmarks ``(L, 2)`` in pixels, or ``None`` if no face.
    """

    t: float
    rgb: np.ndarray
    n_pixels: int
    polygons: dict[str, np.ndarray] = field(default_factory=dict)
    landmarks_xy: np.ndarray | None = None

    @property
    def face_found(self) -> bool:
        """Whether a face was detected and produced at least one valid skin pixel."""
        return self.n_pixels > 0


class FaceRoiExtractor:
    """Per-frame face-skin RGB extractor built on MediaPipe ``FaceLandmarker`` (VIDEO mode).

    Feed frames in time order with :meth:`process`. Use it as a context manager, or call
    :meth:`close` when done.

    Example::

        with FaceRoiExtractor() as ex:
            sample = ex.process(frame_bgr, t_seconds)
            if sample.face_found:
                r, g, b = sample.rgb
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        regions: Mapping[str, Sequence[int]] = ROI_LANDMARKS,
        dark_threshold: int = DARK_THRESHOLD,
        saturation_threshold: int = SATURATION_THRESHOLD,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Create the landmarker.

        Raises:
            FileNotFoundError: If the ``.task`` model is missing. Run
                ``python scripts/download_models.py`` to fetch it.
        """
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"FaceLandmarker model not found at {model_path}. "
                "Run: python scripts/download_models.py"
            )

        self._mp = mp
        self.regions = dict(regions)
        self.dark_threshold = dark_threshold
        self.saturation_threshold = saturation_threshold
        self._last_ts_ms = -1
        options = vision.FaceLandmarkerOptions(
            # Pass the bytes, not the path: MediaPipe can fail on non-ASCII / OneDrive paths.
            base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def process(self, frame_bgr: np.ndarray, t_seconds: float) -> RoiSample:
        """Detect the face in ``frame_bgr`` and return the mean skin RGB at ``t_seconds``.

        Timestamps must be non-decreasing. If two frames map to the same millisecond, the
        later one is nudged forward by 1 ms, as MediaPipe requires.
        """
        ts_ms = max(int(round(t_seconds * 1000.0)), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(image, ts_ms)

        if not result.face_landmarks:
            return RoiSample(t=t_seconds, rgb=np.full(3, np.nan), n_pixels=0)

        h, w = frame_bgr.shape[:2]
        lms = result.face_landmarks[0]
        landmarks_xy = np.array([(lm.x * w, lm.y * h) for lm in lms], dtype=np.float64)
        polygons = landmarks_to_polygons(landmarks_xy, self.regions)
        rgb, n = masked_mean_rgb(frame_bgr, polygons, self.dark_threshold, self.saturation_threshold)
        return RoiSample(t=t_seconds, rgb=rgb, n_pixels=n, polygons=polygons, landmarks_xy=landmarks_xy)

    def close(self) -> None:
        """Release the underlying MediaPipe graph."""
        self._landmarker.close()

    def __enter__(self) -> "FaceRoiExtractor":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
