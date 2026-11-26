"""Tests for rppg.video_io: raw/OpenDML AVI reader and backend selection.

AVIs are built byte by byte, so the parser is tested on the exact structures UBFC-rPPG uses
(multi-RIFF OpenDML, bottom-up 24-bit DIB) without shipping 1 GB files.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from rppg.video_io import OpenCVReader, RawAviReader, is_uncompressed_avi, open_video


def chunk(fourcc: bytes, data: bytes) -> bytes:
    return fourcc + struct.pack("<I", len(data)) + data + (b"\0" if len(data) & 1 else b"")


def lst(kind: bytes, list_type: bytes, *items: bytes) -> bytes:
    body = list_type + b"".join(items)
    return kind + struct.pack("<I", len(body)) + body


def dib_bytes(frame: np.ndarray, bpp: int, bottom_up: bool) -> bytes:
    h, w, _ = frame.shape
    px = frame if bpp == 24 else np.concatenate([frame, np.full((h, w, 1), 255, np.uint8)], axis=2)
    rows = px[::-1] if bottom_up else px
    stride = ((w * bpp // 8) + 3) & ~3
    out = np.zeros((h, stride), np.uint8)
    out[:, : w * bpp // 8] = rows.reshape(h, -1)
    return out.tobytes()


def write_avi(
    path: Path,
    frames: list[np.ndarray | None],  # None = dropped frame (zero-length chunk)
    fps: float = 30.0,
    bpp: int = 24,
    bottom_up: bool = True,
    riff_parts: int = 1,  # >1: split frames into RIFF AVI + AVIX chunks (OpenDML)
    rec_lists: bool = False,
    compression: int = 0,
) -> Path:
    h, w, _ = next(f for f in frames if f is not None).shape
    strh = b"vids" + b"DIB " + struct.pack("<IHHIIIIIIIIhhhh", 0, 0, 0, 0, 1000, int(fps * 1000), 0,
                                         len(frames), 0, 0xFFFFFFFF, 0, 0, 0, w, h)
    strf = struct.pack("<IiiHHIIiiII", 40, w, h if bottom_up else -h, 1, bpp, compression, 0, 0, 0, 0, 0)
    avih = struct.pack("<IIIIIIIIII", int(1e6 / fps), 0, 0, 0, len(frames), 0, 1, 0, w, h) + b"\0" * 16
    hdrl = lst(b"LIST", b"hdrl", chunk(b"avih", avih),
               lst(b"LIST", b"strl", chunk(b"strh", strh), chunk(b"strf", strf), chunk(b"indx", b"\0" * 24)),
               lst(b"LIST", b"odml", chunk(b"dmlh", struct.pack("<I", len(frames)) + b"\0" * 244)))

    def movi(fs: list[np.ndarray | None]) -> bytes:
        items = [chunk(b"00db", b"" if f is None else dib_bytes(f, bpp, bottom_up)) for f in fs]
        if rec_lists:
            items = [lst(b"LIST", b"rec ", it) for it in items]
        # index + junk chunks that the reader must skip, one with an odd size (word padding)
        return lst(b"LIST", b"movi", *items, chunk(b"ix00", b"\0" * 32), chunk(b"JUNK", b"\0" * 7))

    parts = np.array_split(np.arange(len(frames)), riff_parts)
    out = lst(b"RIFF", b"AVI ", hdrl, chunk(b"JUNK", b"\0" * 13), movi([frames[i] for i in parts[0]]),
              chunk(b"idx1", b"\0" * 16))
    for p in parts[1:]:
        out += lst(b"RIFF", b"AVIX", movi([frames[i] for i in p]))
    path.write_bytes(out)
    return path


def make_frames(n: int, h: int = 5, w: int = 7, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(n)]


def read_all(path: Path) -> tuple[list[np.ndarray], list[float]]:
    with open_video(path) as r:
        pairs = list(r)
    return [f for f, _ in pairs], [t for _, t in pairs]


# ---------------------------------------------------------------- raw reader


@pytest.mark.parametrize("bpp", [24, 32])
@pytest.mark.parametrize("bottom_up", [True, False])
def test_reads_exact_pixels_with_row_padding(tmp_path: Path, bpp: int, bottom_up: bool) -> None:
    frames = make_frames(4, h=5, w=7)  # 7*3 = 21 bytes/row -> padded to 24
    path = write_avi(tmp_path / "a.avi", frames, bpp=bpp, bottom_up=bottom_up)
    got, t = read_all(path)
    assert len(got) == 4
    for a, b in zip(got, frames):
        assert a.shape == (5, 7, 3) and a.dtype == np.uint8 and a.flags.c_contiguous
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(t, np.arange(4) * 1000 / 30)


def test_opendml_multi_riff_in_order(tmp_path: Path) -> None:
    frames = make_frames(10)
    path = write_avi(tmp_path / "odml.avi", frames, riff_parts=3)
    with RawAviReader(path) as r:
        assert r.frame_count == 10  # from dmlh, covers all RIFF parts
        assert r.fps == pytest.approx(30.0)
        got = [f for f, _ in r]
    assert len(got) == 10
    for a, b in zip(got, frames):
        np.testing.assert_array_equal(a, b)


def test_dropped_frames_repeat_previous_and_keep_timing(tmp_path: Path) -> None:
    f = make_frames(3)
    path = write_avi(tmp_path / "drop.avi", [f[0], None, f[1], None, None, f[2]], fps=25.0)
    got, t = read_all(path)
    assert len(got) == 6
    for i, ref in enumerate([f[0], f[0], f[1], f[1], f[1], f[2]]):
        np.testing.assert_array_equal(got[i], ref)
    np.testing.assert_allclose(t, np.arange(6) * 40.0)


def test_rec_lists_are_descended(tmp_path: Path) -> None:
    frames = make_frames(3)
    got, _ = read_all(write_avi(tmp_path / "rec.avi", frames, rec_lists=True, riff_parts=2))
    assert len(got) == 3
    np.testing.assert_array_equal(got[2], frames[2])


def test_truncated_file_raises_cleanly(tmp_path: Path) -> None:
    path = write_avi(tmp_path / "t.avi", make_frames(5))
    data = path.read_bytes()
    last_frame_data = data.rfind(b"00db") + 8
    path.write_bytes(data[: last_frame_data + 20])  # cut inside the last frame (e.g. partial download)
    with RawAviReader(path) as r, pytest.raises(ValueError, match="expected"):
        list(r)


# ---------------------------------------------------------------- backend selection


def test_open_video_routes_uncompressed_to_raw_reader(tmp_path: Path) -> None:
    path = write_avi(tmp_path / "raw.avi", make_frames(2))
    assert is_uncompressed_avi(path)
    with open_video(path) as r:
        assert isinstance(r, RawAviReader) and r.backend == "raw-avi"


def test_compressed_avi_goes_to_opencv(tmp_path: Path) -> None:
    path = tmp_path / "mjpg.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (32, 24))
    for f in make_frames(3, h=24, w=32):
        w.write(f)
    w.release()
    assert not is_uncompressed_avi(path)
    with open_video(path) as r:
        assert isinstance(r, OpenCVReader)
        assert len(list(r)) == 3


def test_non_avi_and_garbage(tmp_path: Path) -> None:
    junk = tmp_path / "junk.avi"
    junk.write_bytes(b"RIFF\x10\0\0\0AVI garbage")
    assert not is_uncompressed_avi(junk)
    assert not is_uncompressed_avi(tmp_path / "missing.avi")
    with pytest.raises(FileNotFoundError):
        open_video(tmp_path / "missing.avi")


def test_opencv_fourcc0_writes_i420_which_goes_to_opencv(tmp_path: Path) -> None:
    """OpenCV's fourcc-0 'raw' AVI is actually I420 (YUV 4:2:0), not RGB, so it is not ours."""
    path = tmp_path / "cv_raw.avi"
    w = cv2.VideoWriter(str(path), 0, 30.0, (64, 48))
    assert w.isOpened()
    for f in make_frames(3, h=48, w=64):
        w.write(f)
    w.release()
    assert not is_uncompressed_avi(path)
    with open_video(path) as r:
        assert isinstance(r, OpenCVReader) and len(list(r)) == 3


@pytest.mark.skipif(sys.platform != "win32", reason="Media Foundation is Windows-only")
def test_matches_independent_decoder_msmf(tmp_path: Path) -> None:
    """Windows Media Foundation decodes OpenDML RGB AVIs (OpenCV's FFmpeg segfaults on them):
    its pixels must match ours exactly. This covers the UBFC structure: bottom-up rows,
    padded stride, multiple RIFF parts."""
    frames = make_frames(6, h=48, w=66, seed=3)  # 66*3 = 198 bytes/row -> padded to 200
    path = write_avi(tmp_path / "odml.avi", frames, riff_parts=3)
    cap = cv2.VideoCapture(str(path), cv2.CAP_MSMF)
    if not cap.isOpened():
        pytest.skip("MSMF cannot open this file on this machine")
    theirs = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        theirs.append(f)
    cap.release()
    ours, _ = read_all(path)
    assert len(ours) == len(theirs) == 6
    for a, b, ref in zip(ours, theirs, frames):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, ref)
