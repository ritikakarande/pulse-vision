"""Video file -> mean-RGB skin trace, with an on-disk cache.

Face detection is by far the slowest step (UBFC videos take minutes each), so the
extracted ``(t, rgb)`` trace is cached in an ``.npz`` file. Re-running with another rPPG
method, window length or smoother setting then takes milliseconds.

The cache is invalidated automatically when the source video (path, size, mtime), the
ROI definition/thresholds, the frame downscaling, or :data:`TRACE_CACHE_VERSION` changes.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rppg.face_roi import DARK_THRESHOLD, ROI_LANDMARKS, SATURATION_THRESHOLD, FaceRoiExtractor
from rppg.video_io import open_video

#: Bump when extraction logic changes in a way that should invalidate old caches.
TRACE_CACHE_VERSION = 2  # v2: frames read via rppg.video_io (raw AVI reader)


@dataclass
class RGBTrace:
    """Per-frame mean skin RGB of a video.

    Attributes:
        t: Frame timestamps in seconds from the first frame, shape ``(N,)``.
        rgb: Mean ``[R, G, B]`` per frame, shape ``(N, 3)``. NaN where no face was found.
        n_pixels: Skin pixels averaged per frame, shape ``(N,)``.
        fps: Nominal frame rate reported by the container.
        timestamp_source: ``"container"`` (per-frame presentation times) or
            ``"frame_index"`` (``i / fps``). See :func:`video_timestamps`.
        source: Path of the video this trace came from.
        backend: Reader that decoded the frames (see :func:`rppg.video_io.open_video`).
    """

    t: np.ndarray
    rgb: np.ndarray
    n_pixels: np.ndarray
    fps: float
    timestamp_source: str
    source: str
    backend: str = "unknown"

    @property
    def face_ratio(self) -> float:
        """Fraction of frames where a face (with valid skin pixels) was found."""
        return float(np.mean(self.n_pixels > 0)) if self.n_pixels.size else 0.0

    @property
    def duration_s(self) -> float:
        return float(self.t[-1] - self.t[0]) if self.t.size > 1 else 0.0


def video_timestamps(pos_msec: np.ndarray, fps: float) -> tuple[np.ndarray, str]:
    """Choose per-frame timestamps for a decoded video.

    Phone videos are often variable-frame-rate, so ``i / fps`` can drift from real time.
    The container's per-frame position (``CAP_PROP_POS_MSEC``) is used when it is sane:
    finite, strictly increasing, and with a median frame interval within 25% of ``1/fps``.
    Otherwise this falls back to ``i / fps``.

    Args:
        pos_msec: Per-frame ``CAP_PROP_POS_MSEC`` readings.
        fps: Container-reported FPS. If it is missing or invalid, 30 is assumed for the fallback.

    Returns:
        ``(t_seconds_from_first_frame, source)`` with source ``"container"`` or ``"frame_index"``.
    """
    pos = np.asarray(pos_msec, dtype=np.float64) / 1000.0
    n = pos.shape[0]
    fps_ok = np.isfinite(fps) and 1.0 <= fps <= 240.0
    if n >= 2 and np.all(np.isfinite(pos)):
        d = np.diff(pos)
        if np.all(d > 0) and (not fps_ok or abs(np.median(d) * fps - 1.0) < 0.25):
            return pos - pos[0], "container"
    return np.arange(n) / (fps if fps_ok else 30.0), "frame_index"


def _roi_signature(max_width: int | None) -> str:
    spec = {
        "version": TRACE_CACHE_VERSION,
        "rois": {k: list(v) for k, v in ROI_LANDMARKS.items()},
        "dark": DARK_THRESHOLD,
        "sat": SATURATION_THRESHOLD,
        "max_width": max_width,
    }
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def _video_fingerprint(path: Path) -> dict[str, object]:
    st = path.stat()
    return {"path": str(path.resolve()), "size": st.st_size, "mtime": int(st.st_mtime)}


def extract_trace(
    video_path: str | Path,
    max_width: int | None = 1280,
    progress: bool = True,
    extractor: FaceRoiExtractor | None = None,
) -> RGBTrace:
    """Run face-ROI extraction over every frame of a video file.

    Args:
        video_path: Path to the video.
        max_width: Downscale frames wider than this (``INTER_AREA`` preserves regional
            means), which speeds up 1080p/4K phone footage. ``None`` keeps full resolution.
        progress: Print progress to stderr.
        extractor: Optional existing extractor. Its timestamps must keep increasing, so
            don't reuse one across videos. By default a fresh one is created.

    Raises:
        FileNotFoundError / RuntimeError: If the video is missing or can't be decoded.
    """
    path = Path(video_path)
    reader = open_video(path)  # raises FileNotFoundError / RuntimeError
    fps = float(reader.fps)
    n_total = int(reader.frame_count)

    frames_rgb: list[np.ndarray] = []
    n_px: list[int] = []
    pos_msec: list[float] = []
    own = extractor is None
    ex = extractor or FaceRoiExtractor()
    t_start, last_report = time.perf_counter(), -1
    nominal_dt = 1.0 / fps if 1.0 <= fps <= 240.0 else 1.0 / 30.0
    try:
        i = 0
        for frame, pos in reader:
            pos_msec.append(pos)
            if max_width and frame.shape[1] > max_width:
                scale = max_width / frame.shape[1]
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            # MediaPipe only needs increasing timestamps here; the final ones are chosen afterwards.
            s = ex.process(frame, i * nominal_dt)
            frames_rgb.append(s.rgb)
            n_px.append(s.n_pixels)
            i += 1
            if progress and n_total:
                pct = int(100 * i / n_total)
                if pct // 10 != last_report // 10:
                    last_report = pct
                    el = time.perf_counter() - t_start
                    print(f"  {path.name}: {pct:3d}% ({i}/{n_total} frames, {i / el:.0f} fps)", file=sys.stderr)
    finally:
        reader.close()
        if own:
            ex.close()

    if not frames_rgb:
        raise RuntimeError(f"no frames could be decoded from {path}")
    t, ts_source = video_timestamps(np.array(pos_msec), fps)
    return RGBTrace(t=t, rgb=np.array(frames_rgb), n_pixels=np.array(n_px), fps=fps,
                    timestamp_source=ts_source, source=str(path), backend=reader.backend)


def load_or_extract_trace(
    video_path: str | Path,
    cache_dir: str | Path | None,
    name: str | None = None,
    max_width: int | None = 1280,
    force: bool = False,
    progress: bool = True,
) -> tuple[RGBTrace, bool]:
    """Return the cached trace for ``video_path`` if it is still valid, else extract and cache it.

    Args:
        video_path: Path to the video.
        cache_dir: Cache directory (for example ``results/cache``). ``None`` disables caching.
        name: Cache file stem. Defaults to the video's stem. Pass something unique when
            many videos share a filename (UBFC: every video is ``vid.avi``).
        max_width: See :func:`extract_trace`. It is part of the cache key.
        force: Ignore any cache and re-extract.
        progress: Print progress while extracting.

    Returns:
        ``(trace, from_cache)``.
    """
    path = Path(video_path)
    if cache_dir is None:
        return extract_trace(path, max_width, progress), False

    cache = Path(cache_dir) / f"{name or path.stem}.npz"
    meta = {"fingerprint": _video_fingerprint(path), "signature": _roi_signature(max_width)}
    if cache.is_file() and not force:
        try:
            with np.load(cache, allow_pickle=False) as z:
                if json.loads(str(z["meta"])) == meta:
                    return RGBTrace(t=z["t"], rgb=z["rgb"], n_pixels=z["n_pixels"], fps=float(z["fps"]),
                                    timestamp_source=str(z["timestamp_source"]), source=str(z["source"]),
                                    backend=str(z["backend"])), True
        except (OSError, KeyError, ValueError):
            pass  # unreadable or outdated cache: rebuild it

    trace = extract_trace(path, max_width, progress)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.stem + ".tmp.npz")
    np.savez_compressed(tmp, t=trace.t, rgb=trace.rgb, n_pixels=trace.n_pixels, fps=trace.fps,
                        timestamp_source=trace.timestamp_source, source=trace.source, backend=trace.backend,
                        meta=json.dumps(meta, sort_keys=True))
    tmp.replace(cache)
    return trace, False
