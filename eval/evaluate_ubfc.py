"""Evaluate the rPPG methods on UBFC-rPPG (DATASET_2) against contact-PPG heart rate.

Usage (from the repo root, venv active)::

    python -m eval.evaluate_ubfc --root C:\\datasets\\UBFC-rPPG
    python -m eval.evaluate_ubfc --root C:\\datasets\\UBFC-rPPG --subjects 1 3 4 --method pos
    python -m eval.evaluate_ubfc --window 8 --step 0.5          # root from $UBFC_ROOT

For every subject, the face-ROI RGB trace is extracted once and cached
(``--cache-dir``, default ``results/cache/ubfc_subject<N>.npz``, independent of ``--out``),
then every method runs on it. Ground-truth HR comes
from the subject's PPG through the same windows and filters (see :func:`eval.ubfc.reference_hr`).

By default both the video trace and the PPG use the per-frame timestamps from
``ground_truth.txt`` (``--timestamps gt``). They record capture stalls of up to ~0.25 s
that the AVI's constant frame rate hides.

Outputs in ``<out>``:

* ``ubfc_windows.csv``: one row per subject x method x window (GT and predicted HR, SNRs).
* ``ubfc_per_subject.csv``: metrics per subject and method.
* ``ubfc_summary.csv``: metrics per method, pooled over all windows (``window``: smoothed
  output, ``window_raw``: before the smoother) and per video (``video``: median HR per subject).
* ``ubfc_scatter.png``, ``ubfc_bland_altman.png``: window level, one panel per method.
* ``ubfc/<subject>.png``: HR over time per subject (no video frames are shown).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eval.metrics import compute_metrics  # noqa: E402
from eval.ubfc import UBFCSubject, find_subjects, load_ground_truth, match_windows, reference_hr  # noqa: E402
from rppg.methods import METHODS  # noqa: E402
from rppg.pipeline import HRSeries, RPPGPipeline  # noqa: E402
from rppg.trace import load_or_extract_trace  # noqa: E402

METHOD_COLORS = {"pos": "#1f77b4", "chrom": "#d62728", "green": "#2ca02c"}
WINDOW_FIELDS = ["subject", "method", "time_s", "bpm_gt", "snr_gt_db", "bpm", "bpm_raw", "snr_db"]
METRIC_FIELDS = ["n", "mae", "rmse", "mape", "pearson_r", "bias", "loa_low", "loa_high"]


def evaluate_subject(subject: UBFCSubject, methods: list[str], pipe_kwargs: dict, cache_dir: Path | None,
                     timestamps: str = "gt", max_width: int | None = 1280, force: bool = False,
                     ) -> tuple[list[dict], dict[str, HRSeries], HRSeries, float]:
    """Run every method on one subject and pair its windows with the ground truth.

    Returns:
        ``(window_rows, predictions, reference, face_ratio)``. ``window_rows`` has one dict
        per matched window and method (keys :data:`WINDOW_FIELDS`).
    """
    trace, _ = load_or_extract_trace(subject.video, cache_dir, name=f"ubfc_{subject.name}",
                                     max_width=max_width, force=force)
    gt = load_ground_truth(subject.ground_truth)
    n = min(len(trace.t), gt.t.size)
    if len(trace.t) != gt.t.size:
        print(f"  warning: {subject.name}: {len(trace.t)} video frames but {gt.t.size} GT samples; "
              f"using the first {n}", file=sys.stderr)
    t = gt.t[:n] if timestamps == "gt" else trace.t[:n]
    rgb = trace.rgb[:n]

    ref_pipe = RPPGPipeline(methods[0], **pipe_kwargs)
    ref = reference_hr(t, gt.ppg[:n], ref_pipe)
    rows: list[dict] = []
    preds: dict[str, HRSeries] = {}
    for m in methods:
        pred = RPPGPipeline(m, **pipe_kwargs).process(t, rgb)
        preds[m] = pred
        pi, ri = match_windows(pred.times, ref.times, tol_s=0.5 / ref_pipe.fs)
        for i, j in zip(pi, ri):
            rows.append(dict(subject=subject.name, method=m, time_s=pred.times[i], bpm_gt=ref.bpm[j],
                             snr_gt_db=ref.snr_db[j], bpm=pred.bpm[i], bpm_raw=pred.bpm_raw[i],
                             snr_db=pred.snr_db[i]))
    return rows, preds, ref, trace.face_ratio


def _col(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows], dtype=np.float64)


def _subject_mae(rows: list[dict], method: str) -> float:
    ms = [r for r in rows if r["method"] == method]
    return compute_metrics(_col(ms, "bpm"), _col(ms, "bpm_gt")).mae


def summarize(rows: list[dict], methods: list[str]) -> tuple[list[dict], list[dict]]:
    """Per-subject and summary metric rows from the window rows."""
    by = defaultdict(list)
    for r in rows:
        by[(r["method"], r["subject"])].append(r)
    subjects = list(dict.fromkeys(r["subject"] for r in rows))

    per_subject, summary = [], []
    for m in methods:
        video_pred, video_gt = [], []
        for s in subjects:
            rs = by.get((m, s), [])
            if not rs:
                continue
            pred, gt = _col(rs, "bpm"), _col(rs, "bpm_gt")
            met = compute_metrics(pred, gt)
            ok = np.isfinite(pred) & np.isfinite(gt)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN subject
                med_pred, med_gt = np.nanmedian(pred[ok]) if ok.any() else np.nan, \
                    np.nanmedian(gt[ok]) if ok.any() else np.nan
                per_subject.append(dict(subject=s, method=m, **met.as_dict(),
                                        snr_db_median=np.nanmedian(_col(rs, "snr_db")),
                                        bpm_gt_median=med_gt, bpm_median=med_pred))
            video_pred.append(med_pred)
            video_gt.append(med_gt)
        ms = [r for r in rows if r["method"] == m]
        for level, met in (("window", compute_metrics(_col(ms, "bpm"), _col(ms, "bpm_gt"))),
                           ("window_raw", compute_metrics(_col(ms, "bpm_raw"), _col(ms, "bpm_gt"))),
                           ("video", compute_metrics(np.array(video_pred), np.array(video_gt)))):
            summary.append(dict(method=m, level=level, **met.as_dict()))
    return per_subject, summary


def _fmt(v: object) -> object:
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{v:.4f}"
    return v


def write_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r[k]) for k in fields})


def plot_scatter_and_ba(out: Path, rows: list[dict], summary: list[dict], methods: list[str]) -> None:
    """Window-level scatter (pred vs GT) and Bland-Altman plots, one panel per method."""
    stats = {s["method"]: s for s in summary if s["level"] == "window"}
    allv = np.concatenate([_col(rows, "bpm"), _col(rows, "bpm_gt")])
    allv = allv[np.isfinite(allv)]
    lo, hi = (np.floor(allv.min() / 10) * 10 - 5, np.ceil(allv.max() / 10) * 10 + 5) if allv.size else (40, 180)

    fig_s, ax_s = plt.subplots(1, len(methods), figsize=(4.6 * len(methods), 4.6), squeeze=False)
    fig_b, ax_b = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 4.2), squeeze=False, sharey=True)
    for k, m in enumerate(methods):
        ms = [r for r in rows if r["method"] == m]
        p, g = _col(ms, "bpm"), _col(ms, "bpm_gt")
        ok = np.isfinite(p) & np.isfinite(g)
        p, g = p[ok], g[ok]
        st = stats[m]
        c = METHOD_COLORS.get(m, "k")

        a = ax_s[0, k]
        a.plot([lo, hi], [lo, hi], color="0.5", lw=1, ls="--")
        a.scatter(g, p, s=6, alpha=0.35, color=c, lw=0)
        a.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="ground truth HR (BPM)",
              ylabel="predicted HR (BPM)" if k == 0 else None,
              title=f"{m.upper()}: MAE {st['mae']:.2f}, r = {st['pearson_r']:.3f}")
        a.grid(alpha=0.3)

        b = ax_b[0, k]
        b.scatter((p + g) / 2, p - g, s=6, alpha=0.35, color=c, lw=0)
        for y, ls in ((st["bias"], "-"), (st["loa_low"], "--"), (st["loa_high"], "--")):
            if np.isfinite(y):
                b.axhline(y, color="k", ls=ls, lw=1)
        b.set(xlabel="mean of predicted and GT (BPM)", ylabel="predicted − GT (BPM)" if k == 0 else None,
              title=f"{m.upper()}: bias {st['bias']:+.2f}, LoA [{st['loa_low']:.1f}, {st['loa_high']:.1f}]")
        b.grid(alpha=0.3)
    n_sub = len({r["subject"] for r in rows})
    for fig, name in ((fig_s, "ubfc_scatter.png"), (fig_b, "ubfc_bland_altman.png")):
        fig.suptitle(f"UBFC-rPPG, {n_sub} subjects, one point per window", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / name, dpi=110, bbox_inches="tight")  # keeps axis labels under the suptitle
        plt.close(fig)


def plot_subject(path: Path, name: str, preds: dict[str, HRSeries], ref: HRSeries, per_subject: list[dict]) -> None:
    """HR over time for one subject: GT and every method (top), SNR (bottom)."""
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax.plot(ref.times, ref.bpm, "k-", lw=2, label="GT (contact PPG)")
    mae = {r["method"]: r["mae"] for r in per_subject if r["subject"] == name}
    for m, s in preds.items():
        c = METHOD_COLORS.get(m)
        ax.plot(s.times, s.bpm, "-", color=c, lw=1.3, label=f"{m} (MAE {mae.get(m, np.nan):.2f})")
        ax2.plot(s.times, s.snr_db, "-", color=c, lw=1)
    ax2.plot(ref.times, ref.snr_db, "k-", lw=1, label="GT PPG")
    ax.set(ylabel="HR (BPM)", title=f"{name}: HR over time (time = window end)")
    ax2.set(ylabel="SNR (dB)", xlabel="time (s)")
    ax.legend(fontsize=8, loc="best")
    ax2.legend(fontsize=8, loc="best")
    for a in (ax, ax2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.environ.get("UBFC_ROOT", "data/UBFC-rPPG"),
                        help="UBFC-rPPG folder or its DATASET_2 subfolder (default: $UBFC_ROOT or data/UBFC-rPPG)")
    parser.add_argument("--subjects", type=int, nargs="+", help="subject numbers to evaluate (default: all found)")
    parser.add_argument("--method", default="all", choices=[*sorted(METHODS), "all"], help="default: all")
    parser.add_argument("--window", type=float, default=10.0, help="HR window length in seconds (default: 10)")
    parser.add_argument("--step", type=float, default=1.0, help="seconds between HR estimates (default: 1)")
    parser.add_argument("--min-snr", type=float, help="override HRSmoother min_snr_db (jump gate)")
    parser.add_argument("--timestamps", choices=["gt", "video"], default="gt",
                        help="frame times from ground_truth.txt (default) or from the AVI's frame rate")
    parser.add_argument("--out", default="results", help="output directory (default: results)")
    parser.add_argument("--cache-dir", default="results/cache",
                        help="RGB trace cache, shared by all --out folders (default: results/cache)")
    parser.add_argument("--max-width", type=int, default=1280, help="downscale wider frames (0 = full res)")
    parser.add_argument("--force", action="store_true", help="re-extract traces even if cached")
    parser.add_argument("--no-plots", action="store_true", help="skip all figures")
    args = parser.parse_args(argv)

    try:
        subjects = find_subjects(args.root, args.subjects)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    methods = list(METHODS) if args.method == "all" else [args.method]  # pos, chrom, green
    pipe_kwargs: dict = dict(window_s=args.window, step_s=args.step)
    if args.min_snr is not None:
        pipe_kwargs["smoother_kwargs"] = {"min_snr_db": args.min_snr}
    out = Path(args.out)
    (out / "ubfc").mkdir(parents=True, exist_ok=True)
    print(f"Evaluating {len(subjects)} subject(s) from {args.root} with {', '.join(methods)}")

    rows: list[dict] = []
    plot_data = {}
    for k, sub in enumerate(subjects, 1):
        try:
            r, preds, ref, face = evaluate_subject(sub, methods, pipe_kwargs, Path(args.cache_dir), args.timestamps,
                                                   args.max_width or None, args.force)
        except (OSError, ValueError, RuntimeError) as e:
            print(f"[{k}/{len(subjects)}] {sub.name}: skipped ({e})", file=sys.stderr)
            continue
        rows += r
        plot_data[sub.name] = (preds, ref)
        maes = "  ".join(f"{m} {_subject_mae(r, m):5.2f}" for m in methods)
        print(f"[{k}/{len(subjects)}] {sub.name}: face {100 * face:.0f}%, GT median "
              f"{np.nanmedian(ref.bpm):.1f} BPM, MAE  {maes}")

    if not rows:
        print("error: no subject produced any HR windows", file=sys.stderr)
        return 1
    per_subject, summary = summarize(rows, methods)
    write_rows(out / "ubfc_windows.csv", rows, WINDOW_FIELDS)
    write_rows(out / "ubfc_per_subject.csv", per_subject,
               ["subject", "method", *METRIC_FIELDS, "snr_db_median", "bpm_gt_median", "bpm_median"])
    write_rows(out / "ubfc_summary.csv", summary, ["method", "level", *METRIC_FIELDS])
    if not args.no_plots:
        plot_scatter_and_ba(out, rows, summary, methods)
        for name, (preds, ref) in plot_data.items():
            plot_subject(out / "ubfc" / f"{name}.png", name, preds, ref, per_subject)

    print(f"\n{'method':6s} {'level':10s} {'n':>5s} {'MAE':>6s} {'RMSE':>6s} {'MAPE%':>6s} {'r':>6s} {'bias':>6s}  95% LoA")
    for s in summary:
        print(f"{s['method']:6s} {s['level']:10s} {s['n']:5d} {s['mae']:6.2f} {s['rmse']:6.2f} {s['mape']:6.2f} "
              f"{s['pearson_r']:6.3f} {s['bias']:+6.2f}  [{s['loa_low']:.1f}, {s['loa_high']:.1f}]")
    print(f"\nWrote {out / 'ubfc_summary.csv'}, ubfc_per_subject.csv, ubfc_windows.csv"
          + ("" if args.no_plots else ", ubfc_scatter.png, ubfc_bland_altman.png, ubfc/<subject>.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
