"""Download the MediaPipe FaceLandmarker model into ``models/``.

Usage (from the repo root)::

    python scripts/download_models.py          # skip if already present
    python scripts/download_models.py --force  # re-download
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = REPO_ROOT / "models" / "face_landmarker.task"


def download(url: str, dest: Path, force: bool = False) -> Path:
    """Download ``url`` to ``dest`` atomically (via a ``.part`` file) and sanity-check it.

    The ``.task`` file is a zip bundle, so a successful download must open as a zip.
    """
    if dest.exists() and not force:
        print(f"Already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB). Use --force to re-download.")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}\n        -> {dest}")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(1 << 16):
            f.write(chunk)

    if not zipfile.is_zipfile(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError("Downloaded file is not a valid .task bundle (expected a zip archive).")
    tmp.replace(dest)
    print(f"Done ({dest.stat().st_size / 1e6:.1f} MB).")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-download even if the file exists")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help=f"output path (default: {DEFAULT_DEST})")
    args = parser.parse_args()
    download(MODEL_URL, args.dest, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
