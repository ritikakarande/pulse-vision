# pulse-vision

Estimate heart rate (BPM) from ordinary RGB video of a face using remote
photoplethysmography (rPPG): face landmarks → skin ROIs → mean RGB trace →
POS / CHROM / green → bandpass → Welch PSD peak → BPM.

> Work in progress. Full documentation comes in milestone 8.

## Setup (Windows / PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .
python scripts/download_models.py   # fetches models/face_landmarker.task (~4 MB)
```

## Check the face ROIs

```powershell
python apps/view_roi.py                  # webcam; --camera 1 for another one
python apps/view_roi.py --video clip.mp4
```

Keys: `q` quit · `m` show only the pixels that go into the RGB mean · `l` show all landmarks.

## Heart rate from a video file

```powershell
python apps/run_on_video.py --video clip.mp4 --method all --ref-bpm 72
```

Writes `results/hr_clip.csv` (time_s, bpm, bpm_raw, snr_db, method) and `results/hr_clip.png`.
The face trace is cached in `results/cache/`, so re-runs with `--method`, `--window` or `--step`
are instant. Use `--force` to re-extract. Options: `--name`, `--out`, `--max-width`, `--no-cache`.

For best results: record 30–60 s, sit still, use even front lighting, and use the highest
video quality your camera offers. Lossy compression strips the subtle colour changes rPPG relies on.

## Evaluation on UBFC-rPPG

Get DATASET_2 from the [UBFC-rPPG page](https://sites.google.com/view/ybenezeth/ubfcrppg)
(about 75 GB, so keep it outside OneDrive), laid out as
`<root>/DATASET_2/subject<N>/{vid.avi, ground_truth.txt}`. Then:

```powershell
python -m eval.evaluate_ubfc --root C:\datasets\UBFC-rPPG
```

Ground-truth HR is computed from each subject's contact PPG with the same resampling, filters and
10 s windows as the prediction. Writes `results/ubfc_summary.csv`, `ubfc_per_subject.csv`,
`ubfc_windows.csv`, `ubfc_scatter.png`, `ubfc_bland_altman.png` and `results/ubfc/<subject>.png`.
Options: `--subjects 1 3 4`, `--method`, `--window`, `--step`, `--min-snr`, `--timestamps gt|video`, `--force`.
Face extraction runs at about 16 fps on a laptop CPU (≈1.5 min per subject), and traces are cached.

If you use the dataset, cite Bobbia et al., "Unsupervised skin tissue segmentation for remote
photoplethysmography", Pattern Recognition Letters, 2017.

## Layout

| Path | Purpose |
|---|---|
| `rppg/` | Core library: ROI extraction, signal processing, rPPG methods, HR estimation, pipeline |
| `apps/` | CLIs: ROI viewer, offline video processing, live webcam demo |
| `eval/` | UBFC-rPPG loader, metrics, evaluation script |
| `scripts/` | Model download helper |
| `tests/` | pytest suite |
| `data/`, `models/` | Local datasets and model files (gitignored) |
| `results/` | Generated outputs (gitignored) |
