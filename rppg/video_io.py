"""Video file reading that avoids OpenCV's FFmpeg backend for uncompressed AVIs.

UBFC-rPPG videos are uncompressed 24-bit RGB AVIs over 1 GB, which use the OpenDML ("AVI 2.0")
extension: frames are split across a ``RIFF AVI`` chunk and further ``RIFF AVIX`` chunks.
OpenCV 5.1's bundled FFmpeg *segfaults* (Windows access violation) on the first frame read
of any uncompressed RGB AVI, even a tiny single-part one, and a segfault can't be caught
in Python. Note that OpenCV's own fourcc-0 output is I420, not RGB, so it is unaffected.

Uncompressed AVI frames are raw DIB bitmaps, so no codec is needed. :class:`RawAviReader`
walks the RIFF structure and reads each frame with numpy. It works on any OS, and reading
is disk-bound. :func:`open_video` picks it automatically for uncompressed AVIs and uses
``cv2.VideoCapture`` for everything else.

All readers yield ``(frame_bgr, pos_msec)``: ``frame_bgr`` is an ``(H, W, 3)`` ``uint8``
image in BGR order, top row first. ``pos_msec`` is the container timestamp, or NaN if the
backend can't provide one.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Protocol

import cv2
import numpy as np

BI_RGB = 0  # uncompressed DIB


@dataclass(frozen=True)
class AviStreamInfo:
    """Video stream parameters parsed from an AVI header."""

    width: int
    height: int  # always positive; see bottom_up
    bit_count: int  # 24 or 32
    bottom_up: bool  # DIB rows stored bottom row first (positive biHeight)
    fps: float
    frame_count: int  # from the OpenDML dmlh header when present (covers all RIFF parts)
    stream_index: int

    @property
    def stride(self) -> int:
        """Bytes per row, padded to a multiple of 4 as DIB requires."""
        return ((self.width * self.bit_count // 8) + 3) & ~3

    @property
    def frame_bytes(self) -> int:
        return self.stride * self.height


class VideoReader(Protocol):
    """Common interface of the readers returned by :func:`open_video`."""

    path: Path
    fps: float
    frame_count: int
    backend: str

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]: ...
    def close(self) -> None: ...
    def __enter__(self) -> "VideoReader": ...
    def __exit__(self, *exc: object) -> None: ...


# --------------------------------------------------------------------------------------
# RIFF helpers
# --------------------------------------------------------------------------------------


def _chunks(f: BinaryIO, start: int, end: int) -> Iterator[tuple[bytes, int, int, bytes | None]]:
    """Yield ``(fourcc, data_offset, data_size, list_type)`` for chunks in ``[start, end)``.

    ``list_type`` is the 4-byte form type for ``RIFF`` and ``LIST`` chunks (data_offset
    then points past it), else ``None``. Chunk sizes are clamped to ``end`` so that a
    truncated file ends iteration instead of raising.
    """
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            return
        fourcc, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
        data = pos + 8
        size = min(size, end - data)
        if fourcc in (b"RIFF", b"LIST"):
            list_type = f.read(4)
            yield fourcc, data + 4, max(size - 4, 0), list_type
        else:
            yield fourcc, data, size, None
        pos = data + size + (size & 1)  # chunks are word-aligned


def is_uncompressed_avi(path: str | Path) -> bool:
    """True if ``path`` is an AVI whose first video stream holds uncompressed 24/32-bit DIB frames."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"RIFF" or (f.seek(8), f.read(4))[1] != b"AVI ":
                return False
        _parse_header(Path(path))
        return True
    except (OSError, ValueError, struct.error):
        return False


def _parse_header(path: Path) -> AviStreamInfo:
    size = path.stat().st_size
    with open(path, "rb") as f:
        if f.read(4) != b"RIFF":
            raise ValueError("not a RIFF file")
        riff_size = struct.unpack("<I", f.read(4))[0]
        if f.read(4) != b"AVI ":
            raise ValueError("not an AVI file")
        riff_end = min(8 + riff_size, size)

        hdrl = next(((o, s) for cc, o, s, lt in _chunks(f, 12, riff_end) if cc == b"LIST" and lt == b"hdrl"), None)
        if hdrl is None:
            raise ValueError("AVI has no hdrl header list")

        stream_idx, dmlh_frames, info = -1, None, None
        for cc, off, sz, lt in list(_chunks(f, hdrl[0], hdrl[0] + hdrl[1])):
            if cc == b"LIST" and lt == b"odml":
                for cc2, off2, sz2, _ in _chunks(f, off, off + sz):
                    if cc2 == b"dmlh" and sz2 >= 4:
                        f.seek(off2)
                        dmlh_frames = struct.unpack("<I", f.read(4))[0]
            if cc != b"LIST" or lt != b"strl":
                continue
            stream_idx += 1
            sub = {cc2: (off2, sz2) for cc2, off2, sz2, _ in _chunks(f, off, off + sz)}
            if b"strh" not in sub or b"strf" not in sub:
                continue
            f.seek(sub[b"strh"][0])
            strh = f.read(sub[b"strh"][1])
            if strh[:4] != b"vids" or info is not None:
                continue
            scale, rate = struct.unpack("<II", strh[20:28])
            length = struct.unpack("<I", strh[32:36])[0]
            f.seek(sub[b"strf"][0])
            _, w, h, _, bpp, comp = struct.unpack("<IiiHHI", f.read(20))
            if comp != BI_RGB or bpp not in (24, 32):
                raise ValueError(f"video stream is compressed or unsupported (compression={comp}, bpp={bpp})")
            info = dict(width=w, height=abs(h), bit_count=bpp, bottom_up=h > 0,
                        fps=rate / scale if scale else float("nan"), frame_count=length, stream_index=stream_idx)
        if info is None:
            raise ValueError("AVI has no uncompressed video stream")
        if dmlh_frames:
            info["frame_count"] = dmlh_frames
        return AviStreamInfo(**info)


# --------------------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------------------


class RawAviReader:
    """Reads uncompressed (BI_RGB, 24/32-bit) AVI files, including OpenDML files over 1 GB.

    Frames are taken in file order from the ``movi`` list of the ``RIFF AVI`` chunk and of
    every following ``RIFF AVIX`` chunk. Index chunks (``idx1``, ``ix##``) and ``JUNK`` are
    skipped, and ``LIST rec`` groups are descended into. A zero-length frame chunk is a
    dropped frame: the previous frame is repeated, so timing stays correct. Timestamps
    are ``i / fps`` from the stream header.
    """

    backend = "raw-avi"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.info = _parse_header(self.path)
        self.fps = self.info.fps
        self.frame_count = self.info.frame_count
        self._ids = {f"{self.info.stream_index:02d}db".encode(), f"{self.info.stream_index:02d}dc".encode()}
        self._file: BinaryIO | None = open(self.path, "rb")

    def _frame_chunks(self) -> Iterator[tuple[int, int]]:
        f, end = self._file, self.path.stat().st_size

        def walk(start: int, stop: int) -> Iterator[tuple[int, int]]:
            for cc, off, sz, lt in list(_chunks(f, start, stop)):
                if cc in self._ids:
                    yield off, sz
                elif cc == b"LIST" and lt == b"rec ":
                    yield from walk(off, off + sz)

        for cc, off, sz, lt in list(_chunks(f, 0, end)):
            if cc != b"RIFF" or lt not in (b"AVI ", b"AVIX"):
                continue
            for cc2, off2, sz2, lt2 in list(_chunks(f, off, off + sz)):
                if cc2 == b"LIST" and lt2 == b"movi":
                    yield from walk(off2, off2 + sz2)

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
        if self._file is None:
            raise ValueError("reader is closed")
        info, f = self.info, self._file
        prev: np.ndarray | None = None
        bpp = info.bit_count // 8
        for i, (off, sz) in enumerate(self._frame_chunks()):
            if sz == 0:
                if prev is None:
                    continue  # leading dropped frame: nothing to repeat
                frame = prev
            else:
                if sz < info.frame_bytes:
                    raise ValueError(f"frame {i}: chunk has {sz} bytes, expected {info.frame_bytes}")
                f.seek(off)
                buf = np.frombuffer(f.read(info.frame_bytes), dtype=np.uint8)
                rows = buf.reshape(info.height, info.stride)[:, : info.width * bpp]
                frame = rows.reshape(info.height, info.width, bpp)[:, :, :3]  # DIB is BGR(A)
                if info.bottom_up:
                    frame = frame[::-1]
                frame = np.ascontiguousarray(frame)
            prev = frame
            yield frame, i * 1000.0 / info.fps if info.fps > 0 else math.nan

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "RawAviReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class OpenCVReader:
    """``cv2.VideoCapture`` wrapper with the same interface as :class:`RawAviReader`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {self.path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.backend = f"opencv-{self._cap.getBackendName().lower()}"

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
        while True:
            ok, frame = self._cap.read()
            if not ok:
                return
            yield frame, float(self._cap.get(cv2.CAP_PROP_POS_MSEC))

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> "OpenCVReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_video(path: str | Path) -> VideoReader:
    """Open a video file with the safest available reader.

    Uncompressed AVIs (UBFC-rPPG, raw captures) go to :class:`RawAviReader`; everything else
    goes to OpenCV.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        RuntimeError: If OpenCV can't open a non-raw file.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"video not found: {path}")
    if path.suffix.lower() == ".avi" and is_uncompressed_avi(path):
        return RawAviReader(path)
    return OpenCVReader(path)
