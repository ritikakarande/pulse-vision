"""Live heart-rate demo: webcam -> face ROI -> rPPG -> HR on screen.

Usage (from the repo root, venv active)::

    python apps/live_demo.py                    # webcam 0, POS
    python apps/live_demo.py --camera 1 --method chrom
    python apps/live_demo.py --log results/live_hr.csv
    python apps/live_demo.py --video clip.mp4   # replay a file as if it were live

Keys: ``q``/Esc quit · ``m`` next method · ``r`` restart measurement · ``o`` toggle ROI
overlay · ``s`` save a screenshot to ``results/``.

All three methods run side by side, so switching with ``m`` is instant. The first reading
appears once ``--window`` seconds of continuous face data have been collected. Readings
describe roughly the last window, so they lag real changes by about half a window (~5 s).
For good readings: sit still, face an even light source, and avoid backlight.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from rppg.face_roi import DEFAULT_MODEL_PATH, FaceRoiExtractor, RoiSample
from rppg.hr_estimator import HRSmoother
from rppg.methods import METHODS
from rppg.pipeline import HRReading, RPPGPipeline
from view_roi import draw_overlay, frame_source  # apps/ is on sys.path when run as a script

WINDOW = "pulse-vision: live heart rate"
METHOD_ORDER = [m for m in ("pos", "chrom", "green") if m in METHODS]
# BGR colors
COL_BG = (24, 24, 24)
COL_TEXT = (235, 235, 235)
COL_DIM = (140, 140, 140)
COL_OK = (90, 220, 90)
COL_WARN = (40, 180, 250)
COL_BAD = (70, 70, 235)
COL_PULSE = (80, 200, 255)
PANEL_W = 320
STRIP_H = 150
TREND_S = 60.0


@dataclass
class LiveState:
    """Streaming state of the demo: one pipeline per method plus face/reading bookkeeping.

    This holds no OpenCV or camera objects, so it can be tested with synthetic samples.

    Args:
        method: Method shown initially.
        window_s, step_s: Passed to every :class:`RPPGPipeline`.
        max_gap_s: A face dropout longer than this restarts the warm-up.
    """

    method: str = "pos"
    window_s: float = 10.0
    step_s: float = 1.0
    max_gap_s: float = 0.5
    pipelines: dict[str, RPPGPipeline] = field(init=False)
    latest: dict[str, HRReading] = field(init=False)
    history: dict[str, list[tuple[float, float]]] = field(init=False)
    last_face_t: float | None = field(init=False, default=None)
    face_since: float | None = field(init=False, default=None)
    min_snr_db: float = field(init=False, default=HRSmoother().min_snr_db)

    def __post_init__(self) -> None:
        if self.method not in METHOD_ORDER:
            raise ValueError(f"unknown method {self.method!r}; choose from {METHOD_ORDER}")
        self.reset()

    def reset(self) -> None:
        """Forget all buffered samples and readings."""
        self.pipelines = {m: RPPGPipeline(m, window_s=self.window_s, step_s=self.step_s,
                                          max_gap_s=self.max_gap_s) for m in METHOD_ORDER}
        self.latest = {}
        self.history = {m: [] for m in METHOD_ORDER}
        self.last_face_t = None
        self.face_since = None

    def next_method(self) -> str:
        """Switch to the next method and return its name."""
        self.method = METHOD_ORDER[(METHOD_ORDER.index(self.method) + 1) % len(METHOD_ORDER)]
        return self.method

    def feed(self, t: float, rgb: np.ndarray) -> dict[str, HRReading]:
        """Add one frame's mean RGB (NaN = no face). Returns the methods that produced a new reading."""
        if np.all(np.isfinite(rgb)):
            if self.last_face_t is None or t - self.last_face_t > self.max_gap_s:
                self.face_since = t  # (re)start of continuous face data
            self.last_face_t = t
        new = {}
        for m, pipe in self.pipelines.items():
            r = pipe.update(t, rgb)
            if r is not None:
                new[m] = self.latest[m] = r
                self.history[m].append((r.t, r.bpm))
                while self.history[m] and self.history[m][0][0] < r.t - TREND_S:
                    self.history[m].pop(0)
        return new

    def reading(self, t: float) -> HRReading | None:
        """The current method's latest reading, or ``None`` if there is none or it is stale."""
        r = self.latest.get(self.method)
        if r is None or t - r.t > 2 * self.step_s + self.max_gap_s:
            return None
        if self.face_since is not None and r.t < self.face_since:
            return None  # made before the latest face dropout
        return r

    def status(self, t: float) -> tuple[str, str]:
        """``(kind, message)`` with kind one of ``no_face``, ``warming``, ``low_snr``, ``ok``."""
        if self.last_face_t is None or t - self.last_face_t > self.max_gap_s:
            return "no_face", "No face detected - Look at the camera"
        r = self.reading(t)
        if r is None:
            elapsed = t - (self.face_since if self.face_since is not None else t)
            return "warming", f"Measuring... {min(elapsed, self.window_s):.0f}/{self.window_s:.0f} s - Hold still"
        if r.snr_db < self.min_snr_db:
            return "low_snr", "Weak signal - Hold still, use even lighting"
        return "ok", "Reading"


# ------------------------------------------------------------------------------ drawing


def draw_series(img: np.ndarray, rect: tuple[int, int, int, int], y: np.ndarray, color: tuple[int, int, int],
                x: np.ndarray | None = None, y_range: tuple[float, float] | None = None,
                x_range: tuple[float, float] | None = None, thickness: int = 2) -> None:
    """Draw a line plot of ``y`` (vs ``x``) into ``rect = (x0, y0, w, h)`` of ``img``, in place.

    Axis ranges default to the data's extent. Values outside ``y_range`` are clipped.
    """
    x0, y0, w, h = rect
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(y)
    if ok.sum() < 2 or w < 2 or h < 2:
        return
    xs = np.arange(y.size, dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
    xs, y = xs[ok], y[ok]
    lo, hi = y_range if y_range is not None else (y.min(), y.max())
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    xa, xb = x_range if x_range is not None else (xs[0], xs[-1])
    px = x0 + np.clip((xs - xa) / max(xb - xa, 1e-9), 0, 1) * (w - 1)
    py = y0 + (1 - (np.clip(y, lo, hi) - lo) / (hi - lo)) * (h - 1)
    pts = np.column_stack([px, py]).round().astype(np.int32)
    cv2.polylines(img, [pts], False, color, thickness, cv2.LINE_AA)


def _text(img: np.ndarray, s: str, org: tuple[int, int], scale: float, color: tuple[int, int, int],
          thick: int = 1) -> None:
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render(cam: np.ndarray, state: LiveState, t: float, fps: float) -> np.ndarray:
    """Compose the demo screen: camera (left), HR panel (right), pulse waveform (bottom).

    Args:
        cam: The camera frame, already overlaid. It is resized to 480 px high.
        state: Demo state.
        t: Current time in seconds (the time base used for :meth:`LiveState.feed`).
        fps: Measured processing frame rate, for display.
    """
    h = 480
    cam = cv2.resize(cam, (max(int(round(cam.shape[1] * h / cam.shape[0])), 1), h), interpolation=cv2.INTER_AREA)
    W = cam.shape[1] + PANEL_W
    canvas = np.full((h + STRIP_H, W, 3), COL_BG, np.uint8)
    canvas[:h, : cam.shape[1]] = cam
    px = cam.shape[1] + 20

    kind, msg = state.status(t)
    r = state.reading(t)
    color = {"ok": COL_OK, "low_snr": COL_WARN, "warming": COL_DIM, "no_face": COL_BAD}[kind]

    _text(canvas, "HEART RATE", (px, 40), 0.6, COL_DIM)
    bpm_txt = f"{r.bpm:.0f}" if r is not None else "--"
    _text(canvas, bpm_txt, (px, 130), 3.0, color if r is not None else COL_DIM, 5)
    (tw_bpm, _), _ = cv2.getTextSize(bpm_txt, cv2.FONT_HERSHEY_SIMPLEX, 3.0, 5)
    _text(canvas, "BPM", (px + tw_bpm + 12, 130), 0.8, COL_DIM, 2)
    _text(canvas, f"method: {state.method.upper()}   (m to switch)", (px, 170), 0.5, COL_TEXT)

    # SNR bar: -5 .. 15 dB
    snr = r.snr_db if r is not None else float("nan")
    bx, by, bw, bh = px, 190, PANEL_W - 50, 14
    cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (70, 70, 70), 1)
    if np.isfinite(snr):
        frac = float(np.clip((snr + 5) / 20, 0, 1))
        cv2.rectangle(canvas, (bx + 1, by + 1), (bx + 1 + int(frac * (bw - 2)), by + bh - 1), color, -1)
    gate = bx + int((state.min_snr_db + 5) / 20 * bw)
    cv2.line(canvas, (gate, by - 3), (gate, by + bh + 3), COL_TEXT, 1)
    _text(canvas, f"signal quality (SNR) {snr:.1f} dB" if np.isfinite(snr) else "signal quality (SNR) --",
          (px, by + bh + 20), 0.45, COL_DIM)

    # status message: one line per " - " part
    for i, ln in enumerate(msg.split(" - ")[:2]):
        _text(canvas, ln, (px, 260 + 22 * i), 0.55, color, 1)

    # HR trend over the last minute
    tx, ty, tw, th = px, 320, PANEL_W - 40, 120
    cv2.rectangle(canvas, (tx, ty), (tx + tw, ty + th), (60, 60, 60), 1)
    hist = state.history.get(state.method, [])
    if hist:
        ht = np.array([a for a, _ in hist]); hb = np.array([b for _, b in hist])  # noqa: E702
        lo, hi = np.floor(np.nanmin(hb) / 10) * 10 - 5, np.ceil(np.nanmax(hb) / 10) * 10 + 5
        draw_series(canvas, (tx + 1, ty + 1, tw - 2, th - 2), hb, COL_OK, x=ht, y_range=(lo, hi),
                    x_range=(t - TREND_S, t))
        _text(canvas, f"{hi:.0f}", (tx + tw - 30, ty + 14), 0.4, COL_DIM)
        _text(canvas, f"{lo:.0f}", (tx + tw - 30, ty + th - 4), 0.4, COL_DIM)
    _text(canvas, f"HR trend, last {TREND_S:.0f} s", (tx, ty + th + 18), 0.45, COL_DIM)

    # pulse waveform strip
    sy = h + 10
    _text(canvas, "pulse (filtered, last window)", (10, sy + 12), 0.45, COL_DIM)
    if r is not None:
        draw_series(canvas, (10, sy + 22, W - 20, STRIP_H - 58), r.pulse, COL_PULSE)
    _text(canvas, f"{fps:4.1f} fps   q quit | m method | r restart | o overlay | s screenshot",
          (10, h + STRIP_H - 8), 0.45, COL_DIM)
    return canvas


# ------------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default: 0)")
    parser.add_argument("--video", help="replay a video file instead of the webcam")
    parser.add_argument("--method", default="pos", choices=METHOD_ORDER, help="method shown first (default: pos)")
    parser.add_argument("--window", type=float, default=10.0, help="HR window in seconds (default: 10)")
    parser.add_argument("--step", type=float, default=1.0, help="seconds between readings (default: 1)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="path to face_landmarker.task")
    parser.add_argument("--no-mirror", action="store_true", help="don't mirror the webcam image")
    parser.add_argument("--log", help="write every reading (all methods) to this CSV")
    parser.add_argument("--max-seconds", type=float, default=0, help="stop after this much input time (0 = never)")
    parser.add_argument("--headless", action="store_true", help="no window; print readings (for testing)")
    parser.add_argument("--fast", action="store_true", help="with --video: don't pace playback to real time")
    args = parser.parse_args(argv)

    state = LiveState(method=args.method, window_s=args.window, step_s=args.step)
    frames, is_live, close_source = frame_source(args.video, args.camera)
    mirror = is_live and not args.no_mirror
    pace = not is_live and not args.fast and not args.headless
    show_overlay = True
    log_f = open(args.log, "w", newline="") if args.log else None
    log_w = csv.writer(log_f) if log_f else None
    if log_w:
        log_w.writerow(["time_s", "method", "bpm", "bpm_raw", "snr_db", "accepted"])
    summary: dict[str, list[float]] = {m: [] for m in METHOD_ORDER}
    frame_times: list[float] = []
    wall0 = time.perf_counter()
    t = 0.0

    try:
        with FaceRoiExtractor(model_path=args.model) as extractor:
            for frame, t in frames:
                if args.max_seconds and t > args.max_seconds:
                    break
                if mirror:
                    frame = cv2.flip(frame, 1)
                sample: RoiSample = extractor.process(frame, t)
                new = state.feed(t, sample.rgb)

                for m, r in new.items():
                    summary[m].append(r.bpm)
                    if log_w:
                        log_w.writerow([f"{r.t:.3f}", m, f"{r.bpm:.2f}", f"{r.bpm_raw:.2f}", f"{r.snr_db:.2f}",
                                        int(r.accepted)])
                if args.headless:
                    if state.method in new:
                        r = new[state.method]
                        others = "  ".join(f"{m} {x.bpm:5.1f}" for m, x in new.items() if m != state.method)
                        print(f"t={r.t:6.1f}s  {state.method} {r.bpm:5.1f} BPM  SNR {r.snr_db:5.1f} dB  ({others})")
                    continue

                now = time.perf_counter()
                frame_times = [x for x in frame_times if now - x < 1.0] + [now]
                fps = len(frame_times) - 1 if len(frame_times) > 1 else 0.0
                vis = draw_overlay(frame, sample, fps, False, False, extractor.dark_threshold,
                                   extractor.saturation_threshold, show_panel=False) if show_overlay else frame
                cv2.imshow(WINDOW, render(vis, state, t, fps))
                if pace:  # replay files at their own speed
                    delay = t - (time.perf_counter() - wall0)
                    if delay > 0:
                        time.sleep(delay)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("m"):
                    state.next_method()
                elif key == ord("r"):
                    state.reset()
                elif key == ord("o"):
                    show_overlay = not show_overlay
                elif key == ord("s"):
                    out = Path("results") / f"live_{time.strftime('%Y%m%d_%H%M%S')}.png"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out), render(vis, state, t, fps))
                    print(f"Saved {out}")
    finally:
        close_source()
        if log_f:
            log_f.close()
        cv2.destroyAllWindows()

    print(f"\nRan for {t:.1f} s of input.")
    for m in METHOD_ORDER:
        if summary[m]:
            print(f"  {m:6s} median {np.median(summary[m]):5.1f} BPM over {len(summary[m])} readings")
    if not any(summary.values()):
        print(f"  no readings: needs {args.window:g} s of continuous face data.")
    if args.log:
        print(f"Wrote {args.log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
