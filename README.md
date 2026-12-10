# pulse-vision

[![CI](https://github.com/ritikakarande/pulse-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/ritikakarande/pulse-vision/actions/workflows/ci.yml)

**Heart rate from an ordinary camera, without touching the person.** pulse-vision tracks the face in a webcam
stream or video file, follows tiny colour changes in the skin caused by blood flow, and turns them into beats per
minute. This technique is called remote photoplethysmography (rPPG).

On the 42 subjects of the [UBFC-rPPG](https://sites.google.com/view/ybenezeth/ubfcrppg) benchmark, the POS method
estimates heart rate within **0.98 BPM** (mean absolute error) per 10-second window, and the correlation with a
contact pulse sensor is **r = 0.994**.

<!--
  Demo GIF placeholder. Record your own face with the live demo (press `s` for screenshots, or use a screen
  recorder), save it as docs/images/live_demo.gif, and replace this comment with:
  ![Live demo](docs/images/live_demo.gif)
  Never use footage of UBFC-rPPG subjects 21 or 27.
-->

## How it works

```mermaid
flowchart LR
    A[Video frame] --> B[MediaPipe Face Landmarker<br/>478 landmarks]
    B --> C[Skin ROIs<br/>forehead + both cheeks]
    C --> D[Mean R, G, B<br/>per frame]
    D --> E[Resample to 30 Hz<br/>bridge gaps under 0.5 s]
    E --> F[POS / CHROM / green<br/>RGB → pulse signal]
    F --> G[Detrend + bandpass<br/>0.7–4 Hz]
    G --> H[Welch spectrum peak<br/>+ SNR confidence]
    H --> I[Median-of-3 smoother] --> J[BPM]
```

1. **Find the skin.** MediaPipe's Face Landmarker (Tasks API) places 478 landmarks on the face. Fixed landmark polygons
   select the forehead and both cheeks. These areas have good blood perfusion and no eyes, lips or beard. Shadowed and
   specular pixels are excluded.
2. **Average the colour.** Each frame becomes one `(R, G, B)` sample, or NaN if no face was found. The samples are
   resampled onto an even 30 Hz grid, because webcam frame rates drift. Short dropouts are interpolated. Windows
   containing longer dropouts produce no reading.
3. **Extract the pulse.** Three methods turn the RGB trace into a 1-D pulse signal:
   - **Green** ([Verkruysse 2008](#references)): the green channel alone. Haemoglobin absorbs green light most, but
     every lighting change also shows up in this channel.
   - **CHROM** ([de Haan & Jeanne 2013](#references)): two colour-difference signals combined so that intensity and
     specular changes cancel.
   - **POS** ([Wang et al. 2017](#references)): projects the normalised RGB onto the plane orthogonal to the skin tone,
     cancelling intensity changes while keeping the pulse.
4. **Estimate heart rate.** For each 10 s window, stepped every second: smoothness-priors detrending, then a Butterworth
   bandpass (0.7–4 Hz, 42–240 BPM, zero phase), then the peak of the Welch power spectrum, refined by parabolic
   interpolation. The spectral SNR of the peak measures confidence.
5. **Smooth.** A median of the last 3 estimates. Sudden jumps of more than 15 BPM are rejected when the SNR is low.

The batch pipeline for video files and the streaming pipeline for the live demo share the same per-window code. On a
replayed UBFC video, the two agree within 0.41 BPM.

## Results on UBFC-rPPG

All 42 subjects of DATASET_2: 2,340 windows of 10 s, stepped by 1 s, with the default settings. Subjects' median heart
rates range from 56 to 129 BPM.

| Method | MAE (BPM) | RMSE | MAPE | Pearson r | Bias [95% limits of agreement] | MAE per video |
|---|---|---|---|---|---|---|
| **POS** | **0.98** | **1.84** | **1.04%** | **0.994** | −0.15 [−3.8, +3.4] | **0.49** |
| CHROM | 1.20 | 2.89 | 1.28% | 0.987 | −0.36 [−6.0, +5.3] | 0.51 |
| Green | 6.68 | 16.35 | 6.56% | 0.695 | −5.66 [−35.7, +24.4] | 3.84 |

![Predicted vs ground-truth heart rate, one point per window](docs/images/ubfc_scatter.png)

- **POS and CHROM are reliable on every subject.** POS is under 1 BPM MAE on 31 of 42 subjects, and its worst subject
  is 2.8 BPM.
- **Green fails on 15 of 42 subjects** (MAE > 5 BPM). There it locks onto a spurious low-frequency peak, most likely
  from head motion or lighting, with an SNR of about 0 dB. POS and CHROM are designed to cancel exactly these
  disturbances. The example below shows one such subject:

![Heart rate over time for subject 38: POS and CHROM track the contact sensor, green locks onto 50-85 BPM for much of the recording](docs/images/ubfc_subject38.png)

<details>
<summary>Bland-Altman plots, unsmoothed results and protocol details</summary>

![Bland-Altman plots per method](docs/images/ubfc_bland_altman.png)

**Without the median-of-3 smoother** (`window_raw`), MAE is lower but RMSE is higher: POS 0.66 / 2.24, CHROM
0.79 / 2.56, green 5.82 / 15.41. The smoother removes outliers, but it lags fast heart-rate changes by 1–2 windows,
and UBFC heart rates can swing by 20 BPM within seconds.

**Protocol.**

- *Ground truth.* The ground-truth heart rate is computed from each subject's contact PPG, using the same resampling,
  detrending, bandpass, 10 s windows and spectral peak as the prediction. Windows are paired by end time. The
  pulse oximeter's own HR line is not used: on the subjects checked, it read 2–9 BPM above the PPG-derived rate.
- *Timestamps.* Both signals use the per-frame timestamps logged in `ground_truth.txt`. These capture the camera
  stalls that the AVI's constant frame rate hides. On the 35 subjects where both choices score the same windows, they
  beat evenly spaced timestamps (POS MAE 1.00 vs 1.13).
- *Video level.* "MAE per video" compares the median predicted and ground-truth HR for each subject.

**Comparing with published numbers.** rPPG papers report UBFC-rPPG results under different protocols: whole-video
FFT or windows of other lengths, a different ground truth, and different face cropping. The numbers here benefit from
computing the reference with the same windows and filters, and from temporal smoothing, so they are not directly
comparable to every published table. No method parameter was fitted to UBFC. The smoother's settings were checked on
it and left at their defaults.

</details>

## Quick start

Windows / PowerShell with Python 3.12. MediaPipe does not yet support 3.13.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .
python scripts/download_models.py   # fetches models/face_landmarker.task (~4 MB)
```

On macOS/Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`. The webcam backend is chosen for
Windows (DirectShow); file processing works anywhere.

### Live webcam demo

```powershell
python apps/live_demo.py                  # webcam 0
python apps/live_demo.py --camera 1 --log results/live_hr.csv
```

Shows the camera feed with the skin regions, the heart rate with a signal-quality bar, a one-minute trend, and the
pulse waveform. The first reading appears after 10 s of continuous face data. After that it updates every second and
trails real changes by about 5 s, because each reading covers the last 10 s.

Keys: `q` quit · `m` switch method (all three run in parallel) · `r` restart · `o` toggle the ROI overlay · `s` save a
screenshot. `--video clip.mp4` replays a file as if it were live.

For a good reading: sit still about 50 cm from the camera, light your face evenly from the front (no window behind
you), and compare against a pulse oximeter or smartwatch. Readings marked "Weak signal" are unreliable.

### Heart rate from a video file

```powershell
python apps/run_on_video.py --video clip.mp4 --method all --ref-bpm 72
```

Writes `results/hr_clip.csv` (time_s, bpm, bpm_raw, snr_db, method) and a plot, `results/hr_clip.png`. The face trace
is cached in `results/cache/`, so re-runs with another `--method`, `--window` or `--step` are instant. Use `--force` to
re-extract. Other options: `--name`, `--out`, `--max-width`, `--no-cache`.

Record 30–60 s at the highest quality your camera offers. Lossy compression strips out the subtle colour changes rPPG
relies on (see [Limitations](#limitations)).

### Check the face regions

```powershell
python apps/view_roi.py                  # webcam; --camera 1 for another one
python apps/view_roi.py --video clip.mp4
```

Keys: `q` quit · `m` show only the pixels that go into the RGB mean · `l` show all landmarks.

### Reproduce the UBFC-rPPG evaluation

Download DATASET_2 (about 75 GB) from the [UBFC-rPPG page](https://sites.google.com/view/ybenezeth/ubfcrppg). Keep it
outside cloud-synced folders, laid out as `<root>/DATASET_2/subject<N>/{vid.avi, ground_truth.txt}`. Then:

```powershell
python -m eval.evaluate_ubfc --root C:\datasets\UBFC-rPPG
```

This writes `results/ubfc_summary.csv`, `ubfc_per_subject.csv`, `ubfc_windows.csv`, the scatter and Bland-Altman plots,
and one plot per subject in `results/ubfc/`. Options: `--subjects 1 3 4`, `--method`, `--window`, `--step`,
`--min-snr`, `--timestamps gt|video`, `--out`, `--cache-dir`, `--force`, `--no-plots`.

The first run reads all 75 GB of video, about 1.5 min per subject. The face traces are then cached in
`results/cache/`, and a full re-run takes about 2 minutes.

### Tests

```powershell
python -m pytest
```

134 tests, about 10 s. They use synthetic signals with lighting drift, flicker and sensor noise, and hand-built AVI
files. The UBFC data is not needed. Five tests that need the face model are skipped until
`scripts/download_models.py` has been run.

GitHub Actions runs the full suite, including those five tests, on Windows and Ubuntu for every push to `main` and
every pull request (`.github/workflows/ci.yml`).

## Design notes

- **Always resample before filtering.** Webcam frame rates vary, and filters assume even sampling.
  `signals.resample_uniform` interpolates onto a 30 Hz grid and marks long gaps invalid rather than inventing data.
- **Longer filter padding.** `bandpass` pads by about 3 cycles of the low cutoff, instead of scipy's ~21 samples.
  That is under half a cycle at 0.7 Hz and leaves edge transients in 10 s windows.
- **CHROM, adapted.** The paper bandpasses inside each 1.6 s window, but a 0.7 Hz filter is ill-defined on 1.6 s. Here
  the normalisation uses a 1.6 s moving mean, the bandpass runs once on the full signal, and the mixing weight is still
  estimated per window.
- **SNR widths.** The SNR follows de Haan & Jeanne, but the signal bands are at least as wide as the Hann window's main
  lobe (2/T Hz). With the paper's ±0.1 Hz on 10 s windows, even a pure tone scores only 9.6 dB.
- **Uncompressed AVI reader.** OpenCV 5.1's FFmpeg backend crashes on uncompressed RGB AVIs, including every UBFC video.
  `rppg/video_io.py` parses RIFF/OpenDML AVIs in pure numpy at about 2000 fps. Its output is pixel-identical to Windows
  Media Foundation on 4,716 test frames. Other formats go through OpenCV.
- **A known trade-off.** Under pure white sensor noise, green has a better SNR than POS/CHROM, because their projections
  mix in the noisier red and blue channels. POS/CHROM win as soon as lighting or intensity changes, which is the
  realistic case.

## Limitations

- **Motion.** UBFC subjects sit fairly still. Talking, head turns or walking will degrade all three methods.
- **Compression.** On a synthetic face video, mp4v compression raised the error from ≤ 0.3 to 2–4 BPM, and CHROM
  suffered most. Phone and web-call video is heavily compressed, so record at the highest quality available.
- **Lighting.** Even, steady front lighting works best. Flickering lights, backlight and strong coloured light hurt.
- **Lag.** Each reading covers the last 10 s, so it trails real changes by about 5 s.
- **Not yet validated on a live webcam against a reference device.** The live demo was verified by replaying UBFC
  video, where its error averages about 1.5 BPM against ground truth. Webcam accuracy also depends on auto-exposure, which is not
  locked.
- **Not a medical device.** This is a research and learning project. Do not use it for diagnosis or health decisions.

## Project layout

| Path | Purpose |
|---|---|
| `rppg/` | Core library: face ROIs, signal processing, rPPG methods, HR estimation, pipeline, trace cache, AVI reader |
| `apps/` | Command-line tools: ROI viewer, video-file processing, live webcam demo |
| `eval/` | UBFC-rPPG loader, metrics (MAE, RMSE, MAPE, Pearson r, Bland-Altman), evaluation script |
| `scripts/` | Model download helper |
| `tests/` | pytest suite and synthetic signal generator |
| `docs/images/` | Figures used in this README |
| `data/`, `models/`, `results/` | Local data, model file and generated outputs (gitignored) |

## References

- W. Verkruysse, L. O. Svaasand, J. S. Nelson. "Remote plethysmographic imaging using ambient light."
  *Optics Express* 16(26), 2008.
- G. de Haan, V. Jeanne. "Robust pulse rate from chrominance-based rPPG." *IEEE Transactions on Biomedical
  Engineering* 60(10), 2013.
- W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan. "Algorithmic principles of remote PPG." *IEEE Transactions on
  Biomedical Engineering* 64(7), 2017.
- M. P. Tarvainen, P. O. Ranta-aho, P. A. Karjalainen. "An advanced detrending method with application to HRV
  analysis." *IEEE Transactions on Biomedical Engineering* 49(2), 2002.
- S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, J. Dubois. "Unsupervised skin tissue segmentation for remote
  photoplethysmography." *Pattern Recognition Letters*, 2017. (UBFC-rPPG dataset)
- Google MediaPipe [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker).

## Dataset use

UBFC-rPPG is available for research use. If you use it, cite Bobbia et al. (above). No dataset video frames or faces
appear in this repository or its figures. Under the dataset's terms, the faces of subjects 21 and 27 must never be
shown in any publication.

## License

[MIT](LICENSE) © 2026 Ritika Karande
