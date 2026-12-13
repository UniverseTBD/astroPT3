"""Selective cloud FITS science-plane I/O and bounded disk cache.

Range-reads only the 2D science plane (skipping trailing FITS planes and
extensions) over any ``fsspec`` URI.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from .catalog_uri import default_storage_options

_FITS_BLOCK = 2880
DEFAULT_CHUNK_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_GAP_ROWS = 256
DEFAULT_CONCURRENCY = 8

_BITPIX_TO_DTYPE: dict[int, str] = {
    8: "u1",
    16: ">i2",
    32: ">i4",
    -32: ">f4",
    -64: ">f8",
}
_SCIENCE_EXTNAMES = frozenset({"", "SCI", "SCIENCE", "DATA", "IMAGE"})
_CACHE_ENTRY = re.compile(r"[0-9a-f]{64}\.bin")


class BoundedFileCache:
    """Thread-safe LRU read-through disk cache with atomic writes and a byte cap."""

    def __init__(self, directory: str | Path, max_bytes: int):
        if max_bytes < 1:
            raise ValueError("cache_max_bytes must be a positive integer when cache_dir is set")
        self.directory = Path(directory) / "astropt3-mosaic"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self._lock = threading.Lock()

    @staticmethod
    def key_for(uri: str, tag: str) -> str:
        return hashlib.sha256(f"{uri}|{tag}".encode()).hexdigest()

    def _entry_path(self, key: str) -> Path:
        return self.directory / f"{key}.bin"

    def get(self, key: str) -> bytes | None:
        path = self._entry_path(key)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        try:
            os.utime(path, None)
        except OSError:
            pass
        return data

    def put(self, key: str, data: bytes) -> None:
        if len(data) > self.max_bytes:
            return
        path = self._entry_path(key)
        tmp = self.directory / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp.write_bytes(data)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self._evict(keep=path.name)

    def _evict(self, *, keep: str) -> None:
        with self._lock:
            entries: list[tuple[float, int, Path]] = []
            total = 0
            for child in self.directory.iterdir():
                if not _CACHE_ENTRY.fullmatch(child.name):
                    continue
                try:
                    entry = child.lstat()
                except FileNotFoundError:
                    continue
                if not stat.S_ISREG(entry.st_mode):
                    continue
                entries.append((entry.st_mtime, entry.st_size, child))
                total += entry.st_size
            if total <= self.max_bytes:
                return
            entries.sort(key=lambda item: item[0])
            for _, size, child in entries:
                if total <= self.max_bytes:
                    break
                if child.name == keep:
                    continue
                child.unlink(missing_ok=True)
                total -= size


def open_fs_and_path(
    uri: str, storage_options: Mapping[str, Any] | None = None
) -> tuple[fsspec.AbstractFileSystem, str]:
    """Return ``(filesystem, path_within_fs)`` with anonymous S3 defaults."""
    opts = default_storage_options(uri, storage_options)
    fs, path = fsspec.core.url_to_fs(uri, **opts)
    return fs, path


def read_byte_range(
    fs: fsspec.AbstractFileSystem,
    path: str,
    start: int,
    end: int,
    *,
    cache: BoundedFileCache | None = None,
    cache_uri: str | None = None,
    stop_event: threading.Event | None = None,
) -> bytes:
    """Read byte range ``[start, end)`` through ``fs.cat_file`` with optional disk caching."""
    expected = end - start
    if expected <= 0 or (stop_event is not None and stop_event.is_set()):
        return b""
    cache_key = None
    if cache is not None:
        cache_key = cache.key_for(cache_uri or path, f"{start}:{end}")
        if (cached := cache.get(cache_key)) is not None and len(cached) == expected:
            return cached
    data = bytes(fs.cat_file(path, start=start, end=end))
    if stop_event is not None and stop_event.is_set():
        return b""
    if len(data) != expected:
        raise OSError(f"short range read on {path!r}: got {len(data)} of {expected} bytes")
    if cache is not None and cache_key is not None:
        cache.put(cache_key, data)
    return data


def merge_row_spans(
    spans: Sequence[tuple[int, int]], *, height: int, max_gap_rows: int = DEFAULT_MAX_GAP_ROWS
) -> list[tuple[int, int]]:
    """Clamp and coalesce row intervals ``[y0, y1)`` within ``max_gap_rows``."""
    clamped = sorted((max(0, y0), min(height, y1)) for y0, y1 in spans if y1 > 0 and y0 < height)
    if not clamped:
        return []
    merged = [clamped[0]]
    for y0, y1 in clamped[1:]:
        prev_y0, prev_y1 = merged[-1]
        if y0 - prev_y1 <= max_gap_rows:
            merged[-1] = (prev_y0, max(prev_y1, y1))
        else:
            merged.append((y0, y1))
    return merged


@dataclass(frozen=True)
class MosaicPlaneInfo:
    """Metadata needed to project sky coordinates and range-read a 2D science plane."""

    width: int
    height: int
    dtype: np.dtype
    data_offset: int
    wcs: Any  # astropy.wcs.WCS with celestial projection
    bscale: float = 1.0
    bzero: float = 0.0
    magzero: float | None = None
    blank: int | None = None


def _parse_fits_header_at(
    fs: fsspec.AbstractFileSystem, path: str, offset: int, file_size: int
) -> tuple[fits.Header, int]:
    """Read only the 2880-byte-aligned FITS header starting at ``offset``."""
    raw = bytearray()
    step = 4 * _FITS_BLOCK
    pos = offset
    while True:
        if pos >= file_size:
            raise ValueError(f"truncated FITS header at byte {offset} in {path!r}")
        end = min(pos + step, file_size)
        raw.extend(read_byte_range(fs, path, pos, end))
        end_pos = -1
        for i in range(0, len(raw) - 79, 80):
            if raw[i : i + 4] == b"END " and raw[i + 4 : i + 80] == b" " * 76:
                end_pos = i
                break
        if end_pos >= 0:
            header_bytes = ((end_pos + 80 + _FITS_BLOCK - 1) // _FITS_BLOCK) * _FITS_BLOCK
            if offset + header_bytes > file_size:
                raise ValueError(f"truncated FITS header at byte {offset} in {path!r}")
            if len(raw) < header_bytes:
                raw.extend(read_byte_range(fs, path, offset + len(raw), offset + header_bytes))
            hdr = fits.Header.fromstring(bytes(raw[:header_bytes]).decode("ascii", errors="replace"))
            return hdr, offset + header_bytes
        pos = end
        if pos - offset > 4 * 1024 * 1024:
            raise ValueError(f"FITS header exceeds 4 MiB without END card in {path!r}")


def _fits_hdu_data_bytes(hdr: fits.Header) -> int:
    naxis = int(hdr.get("NAXIS", 0))
    if naxis == 0:
        return 0
    bitpix = abs(int(hdr["BITPIX"])) // 8
    nelem = 1
    for axis in range(1, naxis + 1):
        nelem *= int(hdr[f"NAXIS{axis}"])
    total = bitpix * int(hdr.get("GCOUNT", 1)) * (int(hdr.get("PCOUNT", 0)) + nelem)
    return ((total + _FITS_BLOCK - 1) // _FITS_BLOCK) * _FITS_BLOCK


def read_fits_plane_info(fs: fsspec.AbstractFileSystem, path: str) -> MosaicPlaneInfo:
    """Range-read only FITS header blocks to locate the 2D science image plane."""
    offset = 0
    file_size = int(fs.size(path))
    while offset < file_size:
        hdr, data_offset = _parse_fits_header_at(fs, path, offset, file_size)
        naxis = int(hdr.get("NAXIS", 0))
        extname = str(hdr.get("EXTNAME", "")).strip().upper()
        xtension = str(hdr.get("XTENSION", "IMAGE")).strip().upper()
        if naxis >= 2 and xtension == "IMAGE" and extname in _SCIENCE_EXTNAMES:
            bitpix = int(hdr["BITPIX"])
            if bitpix not in _BITPIX_TO_DTYPE:
                raise ValueError(f"unsupported FITS BITPIX={bitpix} in {path!r}")
            width, height = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
            dtype = np.dtype(_BITPIX_TO_DTYPE[bitpix])
            plane_bytes = width * height * dtype.itemsize
            if width < 1 or height < 1 or data_offset + plane_bytes > file_size:
                raise ValueError(
                    f"truncated FITS science plane in {path!r}: "
                    f"need {data_offset + plane_bytes} bytes, file has {file_size}"
                )
            wcs = WCS(hdr, naxis=2)
            if not wcs.has_celestial:
                raise ValueError(f"FITS science HDU in {path!r} has no celestial sky WCS")
            return MosaicPlaneInfo(
                width=width,
                height=height,
                dtype=dtype,
                data_offset=data_offset,
                wcs=wcs,
                bscale=float(hdr.get("BSCALE", 1.0)),
                bzero=float(hdr.get("BZERO", 0.0)),
                magzero=float(hdr["MAGZERO"]) if "MAGZERO" in hdr else None,
                blank=int(hdr["BLANK"]) if bitpix > 0 and "BLANK" in hdr else None,
            )
        offset = data_offset + _fits_hdu_data_bytes(hdr)
    raise ValueError(f"no 2D science image HDU found in {path!r}")


def read_decoded_row_block(
    fs: fsspec.AbstractFileSystem,
    path: str,
    info: MosaicPlaneInfo,
    y0: int,
    y1: int,
    *,
    out: np.ndarray | None = None,
    cache: BoundedFileCache | None = None,
    cache_uri: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    stop_event: threading.Event | None = None,
) -> np.ndarray:
    """Fetch rows ``[y0, y1)`` concurrently into one float32 array.

    When ``cache`` is set, chunks align to fixed multiples of ``rows_per_chunk``
    so overlapping HATS partitions and repeated subsamples hit the same keys.
    """
    nrows = y1 - y0
    if nrows <= 0 or (stop_event is not None and stop_event.is_set()):
        return np.empty((0, info.width), dtype=np.float32) if out is None else out[:0]
    if out is None:
        out = np.empty((nrows, info.width), dtype=np.float32)
    row_bytes = info.width * info.dtype.itemsize
    rows_per_chunk = nrows if chunk_bytes <= 0 else max(1, chunk_bytes // max(row_bytes, 1))
    scale_needed = info.bscale != 1.0 or info.bzero != 0.0
    bscale, bzero = np.float32(info.bscale), np.float32(info.bzero)

    if cache is not None and chunk_bytes > 0:
        first_grid = (y0 // rows_per_chunk) * rows_per_chunk
        spans = [(g, min(g + rows_per_chunk, info.height)) for g in range(first_grid, y1, rows_per_chunk)]
    else:
        spans = [(y0 + r, y0 + min(r + rows_per_chunk, nrows)) for r in range(0, nrows, rows_per_chunk)]

    def fetch_and_decode(span: tuple[int, int]) -> None:
        if stop_event is not None and stop_event.is_set():
            return
        b0, b1 = span
        buf = read_byte_range(
            fs,
            path,
            info.data_offset + b0 * row_bytes,
            info.data_offset + b1 * row_bytes,
            cache=cache,
            cache_uri=cache_uri,
            stop_event=stop_event,
        )
        if stop_event is not None and stop_event.is_set():
            return
        arr = np.frombuffer(buf, dtype=info.dtype, count=(b1 - b0) * info.width).reshape(b1 - b0, info.width)
        ov0, ov1 = max(y0, b0), min(y1, b1)
        sub = arr[ov0 - b0 : ov1 - b0]
        # FITS BLANK is a stored integer. Compare before scaling or losing int32 precision.
        missing = sub == info.blank if info.blank is not None else None
        dest = out[ov0 - y0 : ov1 - y0]
        if scale_needed:
            dest[:] = sub.astype(np.float32) * bscale + bzero
        else:
            dest[:] = sub
        if missing is not None:
            dest[missing] = np.nan

    if len(spans) == 1 or max_concurrency <= 1:
        for span in spans:
            fetch_and_decode(span)
    else:
        with ThreadPoolExecutor(
            max_workers=min(max_concurrency, len(spans)), thread_name_prefix="mosaic-range"
        ) as pool:
            list(pool.map(fetch_and_decode, spans))
    return out
