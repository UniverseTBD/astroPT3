"""Selective cloud FITS science-plane I/O and bounded disk cache.

Range-reads only the 2D science plane (skipping trailing FITS planes and
extensions) over any ``fsspec`` URI.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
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

from .hf_listing import default_storage_options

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


class BoundedFileCache:
    """Thread-safe LRU read-through disk cache with atomic writes and a byte cap."""

    def __init__(self, directory: str | Path, max_bytes: int):
        if max_bytes < 1:
            raise ValueError("cache_max_bytes must be a positive integer when cache_dir is set")
        self.directory = Path(directory)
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
                if child.name.startswith(".") or not child.name.endswith(".bin"):
                    continue
                try:
                    stat = child.stat()
                except FileNotFoundError:
                    continue
                entries.append((stat.st_mtime, stat.st_size, child))
                total += stat.st_size
            if total <= self.max_bytes:
                return
            entries.sort(key=lambda item: item[0])
            for _, size, child in entries:
                if total <= self.max_bytes:
                    break
                if child.name == keep:
                    continue
                try:
                    child.unlink()
                    total -= size
                except FileNotFoundError:
                    continue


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
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    cache: BoundedFileCache | None = None,
    cache_uri: str | None = None,
    stop_event: threading.Event | None = None,
) -> bytes:
    """Read ``[start, end)`` concurrently in bounded chunks through ``fs.cat_file``."""
    if end <= start or (stop_event is not None and stop_event.is_set()):
        return b""
    cache_key = None
    if cache is not None:
        cache_key = cache.key_for(cache_uri or path, f"{start}:{end}")
        if (cached := cache.get(cache_key)) is not None:
            return cached

    if chunk_bytes <= 0 or (end - start) <= chunk_bytes or max_concurrency <= 1:
        data = bytes(fs.cat_file(path, start=start, end=end))
    else:
        spans = [
            (offset, min(offset + chunk_bytes, end))
            for offset in range(start, end, chunk_bytes)
        ]

        def fetch(span: tuple[int, int]) -> bytes:
            if stop_event is not None and stop_event.is_set():
                return b""
            return bytes(fs.cat_file(path, start=span[0], end=span[1]))

        with ThreadPoolExecutor(
            max_workers=min(max_concurrency, len(spans)), thread_name_prefix="mosaic-range"
        ) as pool:
            parts = list(pool.map(fetch, spans))
        if stop_event is not None and stop_event.is_set():
            return b""
        data = b"".join(parts)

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
    wcs: Any  # astropy.wcs.WCS or callable with world_to_pixel_values(ra, dec)
    bscale: float = 1.0
    bzero: float = 0.0
    magzero: float | None = None


def _parse_fits_header_at(fs: fsspec.AbstractFileSystem, path: str, offset: int) -> tuple[fits.Header, int]:
    """Read only the 2880-byte-aligned FITS header starting at ``offset``."""
    raw = bytearray()
    step = 4 * _FITS_BLOCK
    pos = offset
    while True:
        chunk = bytes(fs.cat_file(path, start=pos, end=pos + step))
        if not chunk:
            raise ValueError(f"truncated FITS header at byte {offset} in {path!r}")
        raw.extend(chunk)
        end_pos = -1
        for i in range(0, len(raw) - 79, 80):
            if raw[i : i + 4] == b"END " and raw[i + 4 : i + 80] == b" " * 76:
                end_pos = i
                break
        if end_pos >= 0:
            header_bytes = ((end_pos + 80 + _FITS_BLOCK - 1) // _FITS_BLOCK) * _FITS_BLOCK
            if len(raw) < header_bytes:
                raw.extend(fs.cat_file(path, start=offset + len(raw), end=offset + header_bytes))
            hdr = fits.Header.fromstring(bytes(raw[:header_bytes]).decode("ascii", errors="replace"))
            return hdr, offset + header_bytes
        pos += len(chunk)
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
        hdr, data_offset = _parse_fits_header_at(fs, path, offset)
        naxis = int(hdr.get("NAXIS", 0))
        extname = str(hdr.get("EXTNAME", "")).strip().upper()
        xtension = str(hdr.get("XTENSION", "IMAGE")).strip().upper()
        if naxis >= 2 and xtension == "IMAGE" and extname in _SCIENCE_EXTNAMES:
            bitpix = int(hdr["BITPIX"])
            if bitpix not in _BITPIX_TO_DTYPE:
                raise ValueError(f"unsupported FITS BITPIX={bitpix} in {path!r}")
            return MosaicPlaneInfo(
                width=int(hdr["NAXIS1"]),
                height=int(hdr["NAXIS2"]),
                dtype=np.dtype(_BITPIX_TO_DTYPE[bitpix]),
                data_offset=data_offset,
                wcs=WCS(hdr, naxis=2),
                bscale=float(hdr.get("BSCALE", 1.0)),
                bzero=float(hdr.get("BZERO", 0.0)),
                magzero=float(hdr["MAGZERO"]) if "MAGZERO" in hdr else None,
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
    cache: BoundedFileCache | None = None,
    cache_uri: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    stop_event: threading.Event | None = None,
) -> np.ndarray:
    """Fetch rows ``[y0, y1)`` directly into one preallocated float32 array.

    When ``cache`` is set, chunks align to fixed multiples of ``rows_per_chunk``
    so overlapping HATS partitions and repeated subsamples hit the same keys.
    """
    nrows = y1 - y0
    out = np.empty((nrows, info.width), dtype=np.float32)
    if nrows <= 0 or (stop_event is not None and stop_event.is_set()):
        return out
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
            chunk_bytes=0,
            max_concurrency=1,
            cache=cache,
            cache_uri=cache_uri,
            stop_event=stop_event,
        )
        if not buf or (stop_event is not None and stop_event.is_set()):
            return
        arr = np.frombuffer(buf, dtype=info.dtype, count=(b1 - b0) * info.width).reshape(b1 - b0, info.width)
        ov0, ov1 = max(y0, b0), min(y1, b1)
        sub = arr[ov0 - b0 : ov1 - b0]
        if scale_needed:
            out[ov0 - y0 : ov1 - y0] = sub.astype(np.float32) * bscale + bzero
        else:
            out[ov0 - y0 : ov1 - y0] = sub

    if len(spans) == 1 or max_concurrency <= 1:
        for span in spans:
            fetch_and_decode(span)
    else:
        with ThreadPoolExecutor(
            max_workers=min(max_concurrency, len(spans)), thread_name_prefix="mosaic-range"
        ) as pool:
            list(pool.map(fetch_and_decode, spans))
    return out


def read_fits_science_strips(
    fs: fsspec.AbstractFileSystem,
    path: str,
    info: MosaicPlaneInfo,
    row_spans: Sequence[tuple[int, int]],
    *,
    cache: BoundedFileCache | None = None,
    cache_uri: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    max_gap_rows: int = DEFAULT_MAX_GAP_ROWS,
    stop_event: threading.Event | None = None,
) -> list[tuple[int, int, np.ndarray]]:
    """Range-read only the requested row strips of an uncompressed 2D science plane."""
    merged = merge_row_spans(row_spans, height=info.height, max_gap_rows=max_gap_rows)
    if not merged:
        return []
    return [
        (
            y0,
            y1,
            read_decoded_row_block(
                fs,
                path,
                info,
                y0,
                y1,
                cache=cache,
                cache_uri=cache_uri,
                chunk_bytes=chunk_bytes,
                max_concurrency=max_concurrency,
                stop_event=stop_event,
            ),
        )
        for y0, y1 in merged
    ]


def read_gzip_fits_plane(
    fs: fsspec.AbstractFileSystem,
    path: str,
    *,
    cache: BoundedFileCache | None = None,
    cache_uri: str | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[MosaicPlaneInfo, np.ndarray]:
    """Fallback reader for gzip-compressed FITS (e.g. OpenUniverse2024 single-exposure frames)."""
    file_size = int(fs.size(path))
    raw = read_byte_range(fs, path, 0, file_size, cache=cache, cache_uri=cache_uri, stop_event=stop_event)
    with fits.open(io.BytesIO(gzip.decompress(raw)), memmap=False) as hdul:
        target = next(
            (
                hdu
                for hdu in hdul
                if hdu.data is not None
                and hdu.data.ndim >= 2
                and str(hdu.header.get("EXTNAME", "")).strip().upper() in _SCIENCE_EXTNAMES
            ),
            None,
        )
        if target is None:
            raise ValueError(f"no 2D science HDU found in compressed FITS {path!r}")
        data = np.asarray(target.data, dtype=np.float32)
        while data.ndim > 2:
            data = data[0]
        hdr = target.header
        info = MosaicPlaneInfo(
            width=data.shape[1],
            height=data.shape[0],
            dtype=np.dtype("float32"),
            data_offset=0,
            wcs=WCS(hdr, naxis=2),
            magzero=float(hdr["MAGZERO"]) if "MAGZERO" in hdr else None,
        )
        return info, data
