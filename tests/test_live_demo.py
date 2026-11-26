"""Tests for apps/live_demo.py: streaming state, status messages, drawing and the headless CLI."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.synthetic import make_rgb_trace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "apps"))
import live_demo  # noqa: E402
from live_demo import LiveState, draw_series, render  # noqa: E402

sys.path.remove(str(REPO / "apps"))
needs_model = pytest.mark.skipif(not (REPO / "models" / "face_landmarker.task").is_file(),
                                 reason="face_landmarker.task not downloaded")


def feed_trace(state: LiveState, t: np.ndarray, rgb: np.ndarray) -> list[tuple[float, str]]:
    """Feed samples one by one and record (t, status kind) after each."""
    out = []
    for ti, x in zip(t, rgb):
        state.feed(ti, x)
        out.append((ti, state.status(ti)[0]))
    return out


def test_warmup_then_reading_close_to_truth() -> None:
    t, rgb = make_rgb_trace(72, fs=30, duration_s=25, noise_std=0.02, seed=1)
    state = LiveState("pos")
    assert state.status(0.0)[0] == "no_face"
    kinds = feed_trace(state, t, rgb)
    assert all(k == "warming" for ti, k in kinds if ti < 9.9)
    assert all(k in ("ok", "low_snr") for ti, k in kinds if ti > 10.1)
    msg = state.status(t[-1])[1]
    assert msg == "Reading"
    r = state.reading(t[-1])
    assert r is not None and abs(r.bpm - 72) < 3 and r.pulse.size == 300
    for m in ("pos", "chrom", "green"):  # all methods run in parallel
        assert abs(state.latest[m].bpm - 72) < 4
        assert len(state.history[m]) >= 14


def test_warming_message_shows_progress() -> None:
    t, rgb = make_rgb_trace(72, fs=30, duration_s=6)
    state = LiveState("pos", window_s=10)
    feed_trace(state, t, rgb)
    kind, msg = state.status(t[-1])
    assert kind == "warming" and "6/10 s" in msg


def test_face_dropout_restarts_warmup() -> None:
    t, rgb = make_rgb_trace(80, fs=30, duration_s=40)
    rgb = rgb.copy()
    gap = (t > 20) & (t < 22)
    rgb[gap] = np.nan
    state = LiveState("chrom")
    kinds = dict(feed_trace(state, t, rgb))
    assert kinds[t[np.flatnonzero(gap)[-1]]] == "no_face"
    after = [k for ti, k in kinds.items() if 22.2 < ti < 31.5]
    assert after and all(k == "warming" for k in after)  # needs a fresh 10 s window
    assert kinds[t[-1]] in ("ok", "low_snr")


def test_low_snr_on_pure_noise() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(600) / 30
    rgb = 150 + rng.standard_normal((600, 3))
    state = LiveState("green")
    kinds = [k for ti, k in feed_trace(state, t, rgb) if ti > 10.5]
    assert "low_snr" in kinds


def test_next_method_and_reset() -> None:
    state = LiveState("pos")
    assert [state.next_method() for _ in range(3)] == ["chrom", "green", "pos"]
    t, rgb = make_rgb_trace(70, fs=30, duration_s=12)
    feed_trace(state, t, rgb)
    assert state.latest
    state.reset()
    assert not state.latest and state.status(t[-1])[0] == "no_face"
    with pytest.raises(ValueError):
        LiveState("ica")


@pytest.mark.parametrize("cam_shape", [(480, 640, 3), (720, 1280, 3)])
def test_render_shapes_before_and_after_readings(cam_shape: tuple[int, int, int]) -> None:
    cam = np.full(cam_shape, 100, np.uint8)
    state = LiveState("pos")
    img = render(cam, state, 0.0, 30.0)
    width = round(cam_shape[1] * 480 / cam_shape[0])
    assert img.shape == (480 + live_demo.STRIP_H, width + live_demo.PANEL_W, 3) and img.dtype == np.uint8
    t, rgb = make_rgb_trace(90, fs=30, duration_s=15)
    feed_trace(state, t, rgb)
    img2 = render(cam, state, float(t[-1]), 30.0)
    assert img2.shape == img.shape
    strip = img2[480 + 25:, :, :]
    assert np.any(np.all(strip == live_demo.COL_PULSE, axis=2))  # pulse waveform was drawn


def test_draw_series_edge_cases() -> None:
    img = np.zeros((50, 100, 3), np.uint8)
    draw_series(img, (0, 0, 100, 50), np.full(10, np.nan), (255, 255, 255))
    draw_series(img, (0, 0, 100, 50), np.array([1.0]), (255, 255, 255))
    assert not img.any()
    draw_series(img, (0, 0, 100, 50), np.full(10, 5.0), (255, 255, 255))  # constant: flat line, no crash
    assert img.any()
    img[:] = 0
    draw_series(img, (10, 10, 30, 20), np.sin(np.linspace(0, 6, 50)), (0, 255, 0),
                x=np.linspace(0, 1, 50), x_range=(0, 2))  # only the left half of the rect is used
    ys, xs = np.nonzero(img[:, :, 1])
    assert xs.min() >= 7 and xs.max() <= 28 and ys.min() >= 7 and ys.max() <= 32  # thick anti-aliased line


@needs_model
def test_headless_cli_on_no_face_video(tmp_path: Path, capsys) -> None:
    path = tmp_path / "blank.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (160, 120))
    for _ in range(30):
        w.write(np.full((120, 160, 3), 90, np.uint8))
    w.release()
    log = tmp_path / "hr.csv"
    assert live_demo.main(["--video", str(path), "--headless", "--log", str(log)]) == 0
    assert "no readings" in capsys.readouterr().out
    assert log.read_text().strip() == "time_s,method,bpm,bpm_raw,snr_db,accepted"
