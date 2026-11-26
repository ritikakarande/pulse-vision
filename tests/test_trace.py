"""Tests for rppg.trace (timestamps, extraction, cache) and the run_on_video CLI."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from rppg.face_roi import DEFAULT_MODEL_PATH
from rppg.trace import load_or_extract_trace, video_timestamps

needs_model = pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="run scripts/download_models.py first")

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- video_timestamps


def test_timestamps_use_container_when_sane() -> None:
    rng = np.random.default_rng(0)
    pos = 1000 * (5.0 + np.cumsum(rng.uniform(0.028, 0.039, 100)))  # VFR phone video, offset start
    t, src = video_timestamps(pos, fps=30.0)
    assert src == "container"
    assert t[0] == 0.0
    np.testing.assert_allclose(t, pos / 1000 - pos[0] / 1000)


@pytest.mark.parametrize(
    "pos, fps",
    [
        (np.zeros(50), 25.0),  # backend reports nothing useful
        (np.r_[np.arange(25), np.arange(25)] * 40.0, 25.0),  # not monotonic
        (np.arange(50) * 100.0, 25.0),  # 10 fps intervals vs 25 fps nominal
        (np.full(50, np.nan), 25.0),
    ],
)
def test_timestamps_fall_back_to_frame_index(pos: np.ndarray, fps: float) -> None:
    t, src = video_timestamps(pos, fps)
    assert src == "frame_index"
    np.testing.assert_allclose(t, np.arange(50) / fps)


def test_timestamps_bad_fps_defaults_to_30() -> None:
    t, src = video_timestamps(np.zeros(10), fps=0.0)
    assert src == "frame_index"
    np.testing.assert_allclose(np.diff(t), 1 / 30)


# ---------------------------------------------------------------- extraction + cache


def write_video(path: Path, n: int = 40, size: tuple[int, int] = (160, 120), fps: float = 20.0) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert w.isOpened()
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), 100 + i % 50, np.uint8))
    w.release()
    return path


@needs_model
def test_extract_no_face_video_and_cache_roundtrip(tmp_path: Path) -> None:
    video = write_video(tmp_path / "blank.avi")
    cache = tmp_path / "cache"

    trace, cached = load_or_extract_trace(video, cache, progress=False)
    assert not cached
    assert trace.t.shape == (40,) and trace.rgb.shape == (40, 3) and trace.n_pixels.shape == (40,)
    assert trace.face_ratio == 0.0 and np.isnan(trace.rgb).all()
    assert trace.fps == pytest.approx(20.0)
    np.testing.assert_allclose(np.diff(trace.t), 1 / 20.0, atol=2e-3)
    assert (cache / "blank.npz").is_file()

    again, cached = load_or_extract_trace(video, cache, progress=False)
    assert cached
    np.testing.assert_array_equal(again.t, trace.t)
    assert again.timestamp_source == trace.timestamp_source

    _, cached = load_or_extract_trace(video, cache, max_width=64, progress=False)
    assert not cached, "changing max_width must invalidate the cache"

    write_video(video, n=30)  # same path, different content
    os.utime(video, (1e9, 1e9))
    changed, cached = load_or_extract_trace(video, cache, max_width=64, progress=False)
    assert not cached and changed.t.shape == (30,)


@needs_model
def test_cache_name_override_and_disable(tmp_path: Path) -> None:
    video = write_video(tmp_path / "vid.avi", n=10)
    load_or_extract_trace(video, tmp_path / "c", name="subject7", progress=False)
    assert (tmp_path / "c" / "subject7.npz").is_file()
    _, cached = load_or_extract_trace(video, None, progress=False)
    assert not cached


def test_missing_video_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_or_extract_trace(tmp_path / "nope.mp4", tmp_path, progress=False)


# ---------------------------------------------------------------- CLI


def _run_cli(*args: str) -> int:
    sys.path.insert(0, str(REPO / "apps"))
    try:
        import run_on_video
    finally:
        sys.path.pop(0)
    return run_on_video.main(list(args))


@needs_model
def test_cli_no_face_video_reports_and_writes_outputs(tmp_path: Path, capsys) -> None:
    video = write_video(tmp_path / "blank.avi")
    code = _run_cli("--video", str(video), "--out", str(tmp_path / "out"), "--method", "all")
    assert code == 1
    assert "no HR windows" in capsys.readouterr().err
    assert (tmp_path / "out" / "hr_blank.png").is_file()
    assert (tmp_path / "out" / "hr_blank.csv").read_text().strip() == "time_s,bpm,bpm_raw,snr_db,method"


def test_cli_missing_video_exit_code(tmp_path: Path) -> None:
    assert _run_cli("--video", str(tmp_path / "nope.mp4"), "--out", str(tmp_path)) == 2
