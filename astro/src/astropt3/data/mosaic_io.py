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
from contextlib import suppress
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
        with suppress(OSError):
            os.utime(path, None)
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
            entries = []
            for child in self.directory.iterdir():
                if not _CACHE_ENTRY.fullmatch(child.name):
                    continue
                with suppress(FileNotFoundError):
                    entry = child.lstat()
                    if stat.S_ISREG(entry.st_mode):
                        entries.append((entry.st_mtime, child, entry.st_size))
            total = sum(size for _, _, size in entries)
            if total <= self.max_bytes:
                return
            for _, child, size in sorted(entries):
                if child.name == keep:
                    continue
                child.unlink(missing_ok=True)
                total -= size
                if total <= self.max_bytes:
                    break


def open_fs_and_path(
    uri: str, storage_options: Mapping[str, Any] | None = None
) -> tuple[fsspec.AbstractFileSystem, str]:
    """Return ``(filesystem, path_within_fs)`` with anonymous S3 defaults."""
    return fsspec.core.url_to_fs(uri, **default_storage_options(uri, storage_options))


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
    merged = []
    for start, end in sorted(spans):
        start, end = max(0, start), min(height, end)
        if start >= end:
            continue
        if merged and start - merged[-1][1] <= max_gap_rows:
            prev, last = merged.pop()
            start, end = prev, max(last, end)
        merged.append((start, end))
    return merged


@dataclass(frozen=True)
class MosaicPlaneInfo:
    """Metadata needed to project sky coordinates and range-read a 2D science plane."""

    width: int
    height: int
    dtype: np.dtype
    data_offset: int
    wcs: WCS
    bscale: float = 1.0
    bzero: float = 0.0
    magzero: float | None = None
    blank: int | None = None
    cache_version: str | None = None


def _cache_version(metadata: Mapping[str, Any]) -> str | None:
    """Use content validators when available. Size alone cannot identify a file."""
    for key in ("ETag", "etag", "Content-MD5", "Digest", "generation", "VersionId"):
        value = metadata.get(key)
        if value and value != "null" and not str(value).startswith("W/"):
            return f"{key}={value}"
    if "mtime" in metadata and "ino" in metadata:
        return f"{metadata['ino']}:{metadata['mtime']}:{metadata.get('created')}:{metadata['size']}"
    return None


def _parse_fits_header_at(
    fs: fsspec.AbstractFileSystem, path: str, offset: int, file_size: int
) -> tuple[fits.Header, int]:
    """Read only the 2880-byte-aligned FITS header starting at ``offset``."""
    raw = bytearray()
    step = 4 * _FITS_BLOCK
    limit = offset + 4 * 1024 * 1024
    for pos in range(offset, min(file_size, limit), step):
        chunk = read_byte_range(fs, path, pos, min(pos + step, file_size))
        raw.extend(chunk)
        for i in range(0, len(chunk), 80):
            if chunk[i : i + 80] == b"END".ljust(80):
                end = pos + (i // _FITS_BLOCK + 1) * _FITS_BLOCK
                if end > file_size:
                    raise ValueError(f"truncated FITS header at byte {offset} in {path!r}")
                header = raw[: end - offset].decode("ascii", errors="replace")
                return fits.Header.fromstring(header), end
    if file_size > limit:
        raise ValueError(f"FITS header exceeds 4 MiB without END card in {path!r}")
    raise ValueError(f"truncated FITS header at byte {offset} in {path!r}")


def read_fits_plane_info(
    fs: fsspec.AbstractFileSystem, path: str, *, refresh: bool = False
) -> MosaicPlaneInfo:
    """Range-read only FITS header blocks to locate the 2D science image plane."""
    offset = 0
    # s3fs can otherwise reuse stale directory listings. HTTP forwards kwargs to aiohttp.
    kwargs = {"refresh": True} if refresh and "s3" in fs.protocol else {}
    metadata = fs.info(path, **kwargs)
    file_size = int(metadata["size"])
    while offset < file_size:
        hdr, data_offset = _parse_fits_header_at(fs, path, offset, file_size)
        naxis = int(hdr.get("NAXIS", 0))
        extname = str(hdr.get("EXTNAME", "")).strip().upper()
        xtension = str(hdr.get("XTENSION", "IMAGE")).strip().upper()
        if naxis < 2 or xtension != "IMAGE" or extname not in _SCIENCE_EXTNAMES:
            offset = data_offset + hdr.data_size_padded
            continue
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
            cache_version=_cache_version(metadata),
        )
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
    rows_per_chunk = max(1, chunk_bytes // row_bytes) if chunk_bytes > 0 else nrows
    if info.cache_version is None:
        cache = None
    else:
        cache_uri = f"{cache_uri or path}|{info.cache_version}"
    aligned = cache is not None and chunk_bytes > 0
    first = y0 - y0 % rows_per_chunk if aligned else y0
    starts = range(first, y1, rows_per_chunk)

    def fetch_and_decode(b0: int) -> None:
        b1 = min(b0 + rows_per_chunk, info.height if aligned else y1)
        buf = read_byte_range(
            fs,
            path,
            info.data_offset + b0 * row_bytes,
            info.data_offset + b1 * row_bytes,
            cache=cache,
            cache_uri=cache_uri,
            stop_event=stop_event,
        )
        if not buf:
            return
        arr = np.frombuffer(buf, dtype=info.dtype).reshape(-1, info.width)
        ov0, ov1 = max(y0, b0), min(y1, b1)
        sub = arr[ov0 - b0 : ov1 - b0]
        dest = out[ov0 - y0 : ov1 - y0]
        # Unsigned FITS integers can have a large offset (e.g. BZERO=2**31).
        # Round only the physical value to float32, and test BLANK in stored units.
        if info.bscale == 1 and info.bzero == 0:
            dest[:] = sub
        else:
            scaled = sub if info.bscale == 1 else np.multiply(sub, info.bscale, dtype=np.float64)
            np.add(scaled, info.bzero, dtype=np.float64, out=dest)
        if info.blank is not None:
            dest[sub == info.blank] = np.nan

    if len(starts) == 1 or max_concurrency <= 1:
        for start in starts:
            fetch_and_decode(start)
    else:
        with ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="mosaic-range") as pool:
            list(pool.map(fetch_and_decode, starts))
    return out
