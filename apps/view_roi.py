"""Visualize the rPPG skin ROIs and their mean RGB on a webcam feed or a video file.

Usage (from the repo root, venv active)::

    python apps/view_roi.py                     # webcam 0
    python apps/view_roi.py --camera 1          # another webcam
    python apps/view_roi.py --video path.mp4    # a video file

Keys: ``q``/Esc quit · ``m`` toggle the skin-mask view · ``l`` toggle all landmarks.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from typing import Callable, Iterator

import cv2
import numpy as np

from rppg.face_roi import DEFAULT_MODEL_PATH, FaceRoiExtractor, RoiSample, roi_mask
from rppg.video_io import open_video

# BGR colors per ROI
ROI_COLORS: dict[str, tuple[int, int, int]] = {
    "forehead": (80, 200, 80),
    "left_cheek": (230, 140, 40),
    "right_cheek": (60, 60, 230),
}
WINDOW = "pulse-vision: ROI viewer"


def frame_source(video: str | None, camera: int) -> tuple[Iterator[tuple[np.ndarray, float]], bool, Callable[[], None]]:
    """Open a video file or a webcam.

    Returns ``(frames, is_live, close)``, where ``frames`` yields ``(frame_bgr, t_seconds)``.
    Files go through :func:`rppg.video_io.open_video`, so uncompressed AVIs (UBFC) are read
    without OpenCV's FFmpeg backend, which crashes on them.
    """
    if video:
        try:
            reader = open_video(video)
        except (FileNotFoundError, RuntimeError) as e:
            sys.exit(f"Could not open video: {e}")
        fps = reader.fps if 1.0 <= reader.fps <= 240.0 else 30.0

        def file_frames() -> Iterator[tuple[np.ndarray, float]]:
            for i, (frame, _) in enumerate(reader):
                yield frame, i / fps

        return file_frames(), False, reader.close

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera, backend)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {camera}. Try --camera 1, or close other apps using it.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    t0 = time.perf_counter()

    def live_frames() -> Iterator[tuple[np.ndarray, float]]:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame, time.perf_counter() - t0

    return live_frames(), True, cap.release


def draw_overlay(
    frame: np.ndarray,
    sample: RoiSample,
    fps: float,
    show_mask: bool,
    show_landmarks: bool,
    dark_threshold: int,
    saturation_threshold: int,
    show_panel: bool = True,
) -> np.ndarray:
    """Return a copy of ``frame`` with ROIs, stats, and optional mask/landmarks drawn.

    ``show_panel=False`` skips the stats/keys text panel (the live demo draws its own).
    """
    out = frame.copy()

    if sample.polygons:
        if show_mask:
            # Dim everything except the pixels that actually go into the mean.
            valid = roi_mask(frame.shape[:2], sample.polygons)
            valid &= frame.max(axis=2) >= dark_threshold
            valid &= frame.max(axis=2) < saturation_threshold
            out = (out * 0.25).astype(np.uint8)
            out[valid] = frame[valid]
        else:
            fill = out.copy()
            for name, poly in sample.polygons.items():
                cv2.fillPoly(fill, [poly], ROI_COLORS.get(name, (255, 255, 255)))
            out = cv2.addWeighted(fill, 0.25, out, 0.75, 0)
        for name, poly in sample.polygons.items():
            cv2.polylines(out, [poly], True, ROI_COLORS.get(name, (255, 255, 255)), 1, cv2.LINE_AA)

    if show_landmarks and sample.landmarks_xy is not None:
        for x, y in sample.landmarks_xy.astype(int):
            cv2.circle(out, (x, y), 1, (200, 200, 200), -1)

    if not show_panel:
        return out

    # Text panel
    lines = [f"FPS {fps:5.1f}"]
    if sample.face_found:
        r, g, b = sample.rgb
        lines += [f"R {r:6.2f}  G {g:6.2f}  B {b:6.2f}", f"skin px {sample.n_pixels}"]
    else:
        lines.append("no face")
    lines.append("q quit | m mask | l landmarks")
    cv2.rectangle(out, (0, 0), (300, 22 * len(lines) + 8), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        color = (0, 0, 255) if text == "no face" else (255, 255, 255)
        cv2.putText(out, text, (8, 22 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", help="path to a video file (default: webcam)")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default: 0)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="path to face_landmarker.task")
    parser.add_argument("--no-mirror", action="store_true", help="don't mirror the webcam display")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    parser.add_argument("--headless", action="store_true", help="no window; print stats (for testing)")
    args = parser.parse_args()

    frames, is_live, close_source = frame_source(args.video, args.camera)
    mirror = is_live and not args.no_mirror
    show_mask = show_landmarks = False
    frame_times: deque[float] = deque(maxlen=30)
    n_frames = n_faces = 0

    with FaceRoiExtractor(model_path=args.model) as extractor:
        # Webcam: wall-clock time. File: time from the frame index (decoding speed doesn't matter).
        for frame, t in frames:
            if mirror:
                frame = cv2.flip(frame, 1)  # flipping before processing keeps overlays aligned

            sample = extractor.process(frame, t)
            n_frames += 1
            n_faces += sample.face_found
            frame_times.append(time.perf_counter())
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0.0

            if args.headless:
                if n_frames % 30 == 1:
                    rgb = "no face" if not sample.face_found else " ".join(f"{c:.2f}" for c in sample.rgb)
                    print(f"t={t:6.2f}s  rgb={rgb}  px={sample.n_pixels}  fps={fps:.1f}")
            else:
                vis = draw_overlay(frame, sample, fps, show_mask, show_landmarks,
                                   extractor.dark_threshold, extractor.saturation_threshold)
                cv2.imshow(WINDOW, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("m"):
                    show_mask = not show_mask
                elif key == ord("l"):
                    show_landmarks = not show_landmarks

            if args.max_frames and n_frames >= args.max_frames:
                break

    close_source()
    cv2.destroyAllWindows()
    print(f"Processed {n_frames} frames, face found in {n_faces} ({100 * n_faces / max(n_frames, 1):.0f}%).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
