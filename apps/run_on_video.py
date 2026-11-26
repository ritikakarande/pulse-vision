"""Estimate heart rate over time from a face video file.

Usage (from the repo root, venv active)::

    python apps/run_on_video.py --video clip.mp4
    python apps/run_on_video.py --video clip.mp4 --method all --ref-bpm 72
    python apps/run_on_video.py --video clip.mp4 --method chrom --window 8 --step 0.5

Writes ``<out>/hr_<name>.csv`` (time_s, bpm, bpm_raw, snr_db, method) and
``<out>/hr_<name>.png`` (normalized RGB trace, filtered pulse, HR and SNR over time).
The face-ROI trace is cached in ``<out>/cache/<name>.npz``, so re-running with another
method or window setting skips face detection.
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rppg.hr_estimator import HRSmoother  # noqa: E402
from rppg.methods import METHODS  # noqa: E402
from rppg.pipeline import HRSeries, RPPGPipeline  # noqa: E402
from rppg.trace import RGBTrace, load_or_extract_trace  # noqa: E402

METHOD_COLORS = {"pos": "#1f77b4", "chrom": "#d62728", "green": "#2ca02c"}


def write_csv(path: Path, results: dict[str, HRSeries]) -> None:
    """Write all methods' HR series to one long-format CSV."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "bpm", "bpm_raw", "snr_db", "method"])
        for method, s in results.items():
            for row in zip(s.times, s.bpm, s.bpm_raw, s.snr_db):
                w.writerow([f"{row[0]:.3f}", *(("" if np.isnan(v) else f"{v:.2f}") for v in row[1:]), method])


def _shade_no_face(ax: plt.Axes, trace: RGBTrace) -> None:
    no_face = trace.n_pixels == 0
    if not no_face.any():
        return
    edges = np.flatnonzero(np.diff(np.r_[0, no_face.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(trace.t[a], trace.t[min(b, len(trace.t) - 1)], color="0.85", lw=0)


def plot_results(path: Path, name: str, trace: RGBTrace, results: dict[str, HRSeries],
                 ref_bpm: float | None, min_snr_db: float) -> None:
    """Save a 4-panel figure: RGB trace, filtered pulse, HR over time, SNR over time."""
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True,
                             gridspec_kw={"height_ratios": [1.2, 1.6, 1.6, 0.9]})
    ax_rgb, ax_pulse, ax_hr, ax_snr = axes

    with warnings.catch_warnings():  # all-NaN columns when no face was ever found
        warnings.simplefilter("ignore", RuntimeWarning)
        norm = 100 * (trace.rgb / np.nanmean(trace.rgb, axis=0) - 1)
    for c, col in enumerate("rgb"):
        ax_rgb.plot(trace.t, norm[:, c], color=col, lw=0.7, label="RGB"[c])
    _shade_no_face(ax_rgb, trace)
    ax_rgb.set_ylabel("RGB\n(% from mean)")
    ax_rgb.legend(loc="upper right", ncol=3, fontsize=8)
    ax_rgb.set_title(f"{name}: face found in {100 * trace.face_ratio:.0f}% of frames "
                     f"({len(trace.t)} frames, {trace.duration_s:.1f} s, timestamps: {trace.timestamp_source})")

    for k, (m, s) in enumerate(results.items()):
        color = METHOD_COLORS.get(m)
        if s.pulse.size:
            z = (s.pulse - s.pulse.mean()) / (s.pulse.std() + 1e-12)
            ax_pulse.plot(s.t_uniform, z - 4 * k, color=color, lw=0.6, label=m)
        if len(s):
            ax_hr.plot(s.times, s.bpm, "-", color=color, lw=1.6, label=f"{m} (median {np.nanmedian(s.bpm):.1f})")
            low = s.snr_db < min_snr_db
            ax_hr.plot(s.times[low], s.bpm_raw[low], "o", mfc="none", color=color, ms=4)
            ax_snr.plot(s.times, s.snr_db, "-", color=color, lw=1.0)
    ax_pulse.set_ylabel("filtered pulse\n(z-score, offset)")
    ax_pulse.set_yticks([])
    if ref_bpm is not None:
        ax_hr.axhline(ref_bpm, color="k", ls="--", lw=1, label=f"reference {ref_bpm:g}")
    ax_hr.set_ylabel("HR (BPM)")
    for ax in (ax_pulse, ax_hr):
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right", fontsize=8)
    ax_hr.text(0.01, 0.03, f"hollow = raw estimate with SNR < {min_snr_db:g} dB  ·  time = window end",
               transform=ax_hr.transAxes, fontsize=7, color="0.4")
    ax_snr.axhline(min_snr_db, color="0.5", ls=":", lw=1)
    ax_snr.set_ylabel("SNR (dB)")
    ax_snr.set_xlabel("time (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True, help="path to the video file")
    parser.add_argument("--method", default="pos", choices=[*sorted(METHODS), "all"], help="rPPG method (default: pos)")
    parser.add_argument("--out", default="results", help="output directory (default: results)")
    parser.add_argument("--name", help="output name (default: video file stem)")
    parser.add_argument("--window", type=float, default=10.0, help="HR window length in seconds (default: 10)")
    parser.add_argument("--step", type=float, default=1.0, help="seconds between HR estimates (default: 1)")
    parser.add_argument("--ref-bpm", type=float, help="reference HR (e.g. from a smartwatch) to draw and compare")
    parser.add_argument("--max-width", type=int, default=1280, help="downscale wider frames (0 = full res)")
    parser.add_argument("--no-cache", action="store_true", help="don't read or write the RGB-trace cache")
    parser.add_argument("--force", action="store_true", help="re-extract even if a valid cache exists")
    args = parser.parse_args(argv)

    video = Path(args.video)
    name = args.name or video.stem
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    try:
        trace, cached = load_or_extract_trace(video, None if args.no_cache else out / "cache", name=name,
                                              max_width=args.max_width or None, force=args.force)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"{'Loaded cached' if cached else 'Extracted'} trace: {len(trace.t)} frames, {trace.duration_s:.1f} s, "
          f"nominal {trace.fps:.2f} fps, face in {100 * trace.face_ratio:.0f}% of frames "
          f"(timestamps: {trace.timestamp_source}, reader: {trace.backend})")

    methods = sorted(METHODS) if args.method == "all" else [args.method]
    results: dict[str, HRSeries] = {}
    for m in methods:
        pipe = RPPGPipeline(m, window_s=args.window, step_s=args.step)
        results[m] = pipe.process(trace.t, trace.rgb)
    min_snr = HRSmoother().min_snr_db

    csv_path, png_path = out / f"hr_{name}.csv", out / f"hr_{name}.png"
    write_csv(csv_path, results)
    plot_results(png_path, name, trace, results, args.ref_bpm, min_snr)

    if not any(len(s) for s in results.values()):
        print(f"warning: no HR windows. The video needs at least {args.window:g} s with a face visible "
              f"(face found in {100 * trace.face_ratio:.0f}% of frames).", file=sys.stderr)
        print(f"Wrote {png_path}")
        return 1

    header = f"{'method':6s} {'median BPM':>10s} {'IQR':>11s} {'median SNR':>10s} {'windows':>8s}"
    if args.ref_bpm is not None:
        header += f" {'MAE vs ref':>10s}"
    print("\n" + header)
    for m, s in results.items():
        ok = np.isfinite(s.bpm)
        q1, q3 = np.nanpercentile(s.bpm, [25, 75]) if ok.any() else (np.nan, np.nan)
        line = (f"{m:6s} {np.nanmedian(s.bpm):10.1f} {f'{q1:.1f}-{q3:.1f}':>11s} "
                f"{np.nanmedian(s.snr_db):9.1f}dB {f'{ok.sum()}/{len(s)}':>8s}")
        if args.ref_bpm is not None:
            line += f" {np.nanmean(np.abs(s.bpm - args.ref_bpm)):10.1f}"
        print(line)
    print(f"\nWrote {csv_path}\nWrote {png_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
