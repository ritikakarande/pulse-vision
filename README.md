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

## Layout

| Path | Purpose |
|---|---|
| `rppg/` | Core library: ROI extraction, signal processing, rPPG methods, HR estimation, pipeline |
| `apps/` | CLIs: ROI viewer, offline video processing, live webcam demo |
| `eval/` | UBFC-rPPG loader, metrics, evaluation script |
| `scripts/` | Model download helper |
| `tests/` | pytest suite |
| `data/`, `models/` | Local datasets and model files (gitignored) |
| `results/` | Evaluation outputs (`results/cache/` gitignored) |
