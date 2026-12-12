"""Async sky-tile FITS/ASDF mosaic cutout streamer for cloud-native space archives.

Streams Euclid DR1 ``MER`` FITS mosaics (``s3://nasa-irsa-euclid-dr1/dr1/MER/``),
OpenUniverse2024 Roman testbed FITS coadds, and Roman WFI Level-3 ASDF mosaics
without pre-cutting postage stamps on disk.

Key properties:
- **Byte hygiene:** range-reads only the science plane (skipping auxiliary FITS
  planes/extensions and ASDF ``err``/``dq``/``weight``/``context`` blocks) and
  coalesces row-strips when objects occupy a subset of a tile.
- **Euclid MER NIR downsampling:** 3x3 flux-conserving sums bring ``Y/J/H`` from
  MER's resampled ``0.10"/pix`` grid back to native NISP ``0.30"/pix`` (``~29"``
  FOV matching LegacySurvey at ``96x96``).
- **Spatial decorrelation & latency hiding:** prefetches tiles asynchronously
  into a ``4-8`` tile in-RAM cutout shuffle ring and exposes an optional bounded
  local read-through file cache for ``$SCRATCH``/NVMe amortization.
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import io
import os
import struct
import threading
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
import yaml
from astropy.io import fits
from astropy.wcs import WCS

from .band_registry import BAND_REGISTRY
from .hf_listing import default_storage_options

_FITS_BLOCK = 2880
_DEFAULT_CHUNK_BYTES = 32 * 1024 * 1024
_DEFAULT_MAX_GAP_ROWS = 256
_DEFAULT_CONCURRENCY = 8

_BITPIX_TO_DTYPE: dict[int, str] = {
    8: "u1",
    16: ">i2",
    32: ">i4",
    -32: ">f4",
    -64: ">f8",
}

_ASDF_BLOCK_MAGIC = b"\xd3BLK"
_ASDF_DATATYPES: dict[str, str] = {
    "int8": "i1",
    "uint8": "u1",
    "int16": "i2",
    "uint16": "u2",
    "int32": "i4",
    "uint32": "u4",
    "int64": "i8",
    "uint64": "u8",
    "float32": "f4",
    "float64": "f8",
}

# Euclid MER resamples NISP Y/J/H onto VIS's 0.10"/pix grid; 3x3 flux sum restores native 0.30"/pix.
EUCLID_MER_BANDS = ("euclid-vis", "euclid-y", "euclid-j", "euclid-h")
EUCLID_MER_DOWNSAMPLE: dict[str, int] = {
    "euclid-vis": 1,
    "euclid-y": 3,
    "euclid-j": 3,
    "euclid-h": 3,
}
_EUCLID_MER_PATTERNS: dict[str, tuple[str, str]] = {
    "euclid-vis": ("VIS", "BGSUB-MOSAIC-VIS"),
    "euclid-y": ("NISP", "BGSUB-MOSAIC-NIR-Y"),
    "euclid-j": ("NISP", "BGSUB-MOSAIC-NIR-J"),
    "euclid-h": ("NISP", "BGSUB-MOSAIC-NIR-H"),
}
_SCIENCE_EXTNAMES = frozenset({"", "SCI", "SCIENCE", "DATA", "IMAGE"})


# -- optional bounded local read-through cache ($SCRATCH / NVMe) --------------


class BoundedFileCache:
    """Thread- and multi-process-safe LRU read-through disk cache with a byte cap."""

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
        tmp.write_bytes(data)
        os.replace(tmp, path)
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


# -- fsspec helpers and concurrent chunked range-reads ------------------------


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
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    max_concurrency: int = _DEFAULT_CONCURRENCY,
    cache: BoundedFileCache | None = None,
    cache_uri: str | None = None,
) -> bytes:
    """Read ``[start, end)`` concurrently in bounded chunks through ``fs.cat_file``."""
    if end <= start:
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
        workers = min(max_concurrency, len(spans))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mosaic-range") as pool:
            parts = list(pool.map(lambda span: fs.cat_file(path, start=span[0], end=span[1]), spans))
        data = b"".join(parts)

    if cache is not None and cache_key is not None:
        cache.put(cache_key, data)
    return data


def merge_row_spans(
    spans: Sequence[tuple[int, int]], *, height: int, max_gap_rows: int = _DEFAULT_MAX_GAP_ROWS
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


# -- selective FITS science-plane reader --------------------------------------


@dataclass(frozen=True)
class MosaicPlaneInfo:
    """Metadata needed to project sky coordinates and range-read a 2D science plane."""

    width: int
    height: int
    dtype: np.dtype
    data_offset: int
    wcs: Any  # astropy.wcs.WCS or callable object with world_to_pixel_values(ra, dec)
    bscale: float = 1.0
    bzero: float = 0.0
    magzero: float | None = None
    compressed_format: str | None = None  # None for raw uncompressed plane; e.g. 'fits.gz', 'zlib', 'bzp2', 'lz4 '
    compressed_size: int | None = None
    extra_meta: dict[str, Any] | None = None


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
        # Scan 80-byte cards for END marker.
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
    pcount = int(hdr.get("PCOUNT", 0))
    gcount = int(hdr.get("GCOUNT", 1))
    total = bitpix * gcount * (pcount + nelem)
    return ((total + _FITS_BLOCK - 1) // _FITS_BLOCK) * _FITS_BLOCK


def read_fits_plane_info(fs: fsspec.AbstractFileSystem, path: str) -> MosaicPlaneInfo:
    """Range-read only FITS header blocks to locate the 2D science image plane."""
    if path.endswith(".gz"):
        return MosaicPlaneInfo(
            width=0, height=0, dtype=np.dtype("float32"), data_offset=0, wcs=None, compressed_format="fits.gz"
        )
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
            magzero = float(hdr["MAGZERO"]) if "MAGZERO" in hdr else None
            return MosaicPlaneInfo(
                width=int(hdr["NAXIS1"]),
                height=int(hdr["NAXIS2"]),
                dtype=np.dtype(_BITPIX_TO_DTYPE[bitpix]),
                data_offset=data_offset,
                wcs=WCS(hdr, naxis=2),
                bscale=float(hdr.get("BSCALE", 1.0)),
                bzero=float(hdr.get("BZERO", 0.0)),
                magzero=magzero,
            )
        offset = data_offset + _fits_hdu_data_bytes(hdr)
    raise ValueError(f"no 2D science image HDU found in {path!r}")


def _decode_plane_buffer(
    buf: bytes, height: int, width: int, dtype: np.dtype, *, bscale: float = 1.0, bzero: float = 0.0
) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=dtype, count=height * width).reshape(height, width).astype(np.float32)
    if bscale != 1.0 or bzero != 0.0:
        arr = arr * np.float32(bscale) + np.float32(bzero)
    return arr


def _read_decoded_row_block(
    fs: fsspec.AbstractFileSystem,
    path: str,
    info: MosaicPlaneInfo,
    y0: int,
    y1: int,
    *,
    cache: BoundedFileCache | None = None,
    cache_uri: str | None = None,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    max_concurrency: int = _DEFAULT_CONCURRENCY,
) -> np.ndarray:
    """Fetch rows ``[y0, y1)`` directly into one preallocated float32 array (no 3x bytes copy)."""
    nrows = y1 - y0
    out = np.empty((nrows, info.width), dtype=np.float32)
    if nrows <= 0:
        return out
    row_bytes = info.width * info.dtype.itemsize
    rows_per_chunk = nrows if chunk_bytes <= 0 else max(1, chunk_bytes // max(row_bytes, 1))
    scale_needed = info.bscale != 1.0 or info.bzero != 0.0
    bscale, bzero = np.float32(info.bscale), np.float32(info.bzero)

    def fetch_and_decode(span: tuple[int, int]) -> None:
        r0, r1 = span
        start = info.data_offset + (y0 + r0) * row_bytes
        end = info.data_offset + (y0 + r1) * row_bytes
        buf = read_byte_range(
            fs, path, start, end,
            chunk_bytes=0, max_concurrency=1,
            cache=cache, cache_uri=cache_uri,
        )
        arr = np.frombuffer(buf, dtype=info.dtype, count=(r1 - r0) * info.width).reshape(r1 - r0, info.width)
        if scale_needed:
            out[r0:r1] = arr.astype(np.float32) * bscale + bzero
        else:
            out[r0:r1] = arr

    spans = [(r, min(r + rows_per_chunk, nrows)) for r in range(0, nrows, rows_per_chunk)]
    if len(spans) == 1 or max_concurrency <= 1:
        for span in spans:
            fetch_and_decode(span)
    else:
        with ThreadPoolExecutor(max_workers=min(max_concurrency, len(spans)), thread_name_prefix="mosaic-range") as pool:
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
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    max_concurrency: int = _DEFAULT_CONCURRENCY,
    max_gap_rows: int = _DEFAULT_MAX_GAP_ROWS,
) -> list[tuple[int, int, np.ndarray]]:
    """Range-read only the requested row strips of a FITS science plane."""
    merged = merge_row_spans(row_spans, height=info.height, max_gap_rows=max_gap_rows)
    if not merged:
        return []
    return [
        (
            y0,
            y1,
            _read_decoded_row_block(
                fs, path, info, y0, y1,
                cache=cache, cache_uri=cache_uri,
                chunk_bytes=chunk_bytes, max_concurrency=max_concurrency,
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
) -> tuple[MosaicPlaneInfo, np.ndarray]:
    """Fallback reader for gzip-compressed FITS (e.g. OpenUniverse2024 single-exposure frames)."""
    file_size = int(fs.size(path))
    raw = read_byte_range(fs, path, 0, file_size, cache=cache, cache_uri=cache_uri)
    with fits.open(io.BytesIO(gzip.decompress(raw)), memmap=False) as hdul:
        target = next(
            (hdu for hdu in hdul if hdu.data is not None and hdu.data.ndim >= 2
             and str(hdu.header.get("EXTNAME", "")).strip().upper() in _SCIENCE_EXTNAMES),
            None,
        )
        if target is None:
            raise ValueError(f"no 2D science HDU found in compressed FITS {path!r}")
        data = np.asarray(target.data, dtype=np.float32)
        while data.ndim > 2:
            data = data[0]
        hdr = target.header
        magzero = float(hdr["MAGZERO"]) if "MAGZERO" in hdr else None
        info = MosaicPlaneInfo(
            width=data.shape[1],
            height=data.shape[0],
            dtype=np.dtype("float32"),
            data_offset=0,
            wcs=WCS(hdr, naxis=2),
            magzero=magzero,
        )
        return info, data


# -- selective ASDF science-block reader (Roman WFI L3 readiness) -------------


class _AsdfTreeLoader(yaml.SafeLoader):
    """YAML loader that parses ASDF custom-tagged nodes into plain Python containers."""


def _asdf_multi_constructor(loader: yaml.SafeLoader, tag_suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.MappingNode):
        val = loader.construct_mapping(node, deep=True)
        val["_asdf_tag"] = tag_suffix
        return val
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_AsdfTreeLoader.add_multi_constructor("", _asdf_multi_constructor)


def _read_asdf_yaml_tree(fs: fsspec.AbstractFileSystem, path: str, file_size: int) -> tuple[dict[str, Any], int]:
    """Range-read only the leading ASDF YAML header tree without touching binary blocks."""
    raw = bytearray()
    step = 64 * 1024
    pos = 0
    while pos < file_size:
        end = min(file_size, pos + step)
        chunk = bytes(fs.cat_file(path, start=pos, end=end))
        if not chunk:
            break
        raw.extend(chunk)
        for marker in (b"\n...\n", b"\n...\r\n", b"\r\n...\r\n"):
            idx = raw.find(marker)
            if idx >= 0:
                tree_end = idx + len(marker)
                tree = yaml.load(bytes(raw[: idx + 4]).decode("utf-8"), Loader=_AsdfTreeLoader)
                if not isinstance(tree, dict):
                    raise ValueError(f"invalid ASDF root tree in {path!r}")
                return tree, tree_end
        pos = end
        if pos > 8 * 1024 * 1024:
            raise ValueError(f"ASDF YAML header exceeds 8 MiB in {path!r}")
    raise ValueError(f"ASDF YAML end marker '...' not found in {path!r}")


def _read_asdf_block_offset(
    fs: fsspec.AbstractFileSystem, path: str, file_size: int, tree_end: int, block_index: int
) -> int:
    """Locate ``block_index`` via the trailing ``#ASDF BLOCK INDEX`` or O(blocks) header hops."""
    tail_start = max(tree_end, file_size - 16 * 1024)
    tail = bytes(fs.cat_file(path, start=tail_start, end=file_size))
    marker = b"#ASDF BLOCK INDEX"
    if (idx := tail.find(marker)) >= 0:
        index_yaml = tail[idx:].decode("utf-8", errors="replace")
        offsets = yaml.safe_load(index_yaml)
        if isinstance(offsets, list) and 0 <= block_index < len(offsets):
            return int(offsets[block_index])

    # Fallback: skip non-target blocks by reading only each block's 54-byte header.
    pos = tree_end
    # Advance to the first block magic (tolerate small padding between YAML and block 0).
    probe = bytes(fs.cat_file(path, start=pos, end=min(file_size, pos + 4096)))
    magic_at = probe.find(_ASDF_BLOCK_MAGIC)
    if magic_at < 0:
        raise ValueError(f"no ASDF binary block found after YAML tree in {path!r}")
    pos += magic_at
    for current in range(block_index + 1):
        if current == block_index:
            return pos
        hdr = bytes(fs.cat_file(path, start=pos, end=pos + 54))
        if len(hdr) < 54 or hdr[:4] != _ASDF_BLOCK_MAGIC:
            raise ValueError(f"corrupt ASDF block header at byte {pos} in {path!r}")
        header_size = struct.unpack(">H", hdr[4:6])[0]
        allocated_size = struct.unpack(">Q", hdr[14:22])[0]
        pos += 6 + header_size + allocated_size
    raise ValueError(f"ASDF block index {block_index} out of range in {path!r}")


def _extract_asdf_wcs(tree: dict[str, Any]) -> Any:
    """Extract a sky-to-pixel WCS projector from Roman/generic ASDF metadata."""
    roman = tree.get("roman") if isinstance(tree.get("roman"), dict) else {}
    meta = roman.get("meta") if isinstance(roman.get("meta"), dict) else tree.get("meta", {})
    if not isinstance(meta, dict):
        meta = {}
    wcsinfo = meta.get("wcsinfo") if isinstance(meta.get("wcsinfo"), dict) else None
    fits_wcs = meta.get("wcs_fits") if isinstance(meta.get("wcs_fits"), dict) else None
    raw_wcs = meta.get("wcs") if isinstance(meta.get("wcs"), dict) else tree.get("wcs")

    # 1. Explicit FITS-WCS mapping (common in synthetic/Roman preview headers and wcsinfo).
    for candidate in (fits_wcs, wcsinfo, raw_wcs):
        if not isinstance(candidate, dict):
            continue
        upper = {str(k).upper(): v for k, v in candidate.items()}
        if "CRVAL1" in upper and "CRVAL2" in upper and "CRPIX1" in upper and "CRPIX2" in upper:
            hdr = fits.Header()
            for key in (
                "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "CRVAL1", "CRVAL2",
                "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2",
                "CDELT1", "CDELT2", "PC1_1", "PC1_2", "PC2_1", "PC2_2",
                "RADESYS", "LONPOLE", "LATPOLE",
            ):
                if key in upper and upper[key] is not None:
                    hdr[key] = upper[key]
            hdr.setdefault("CTYPE1", "RA---TAN")
            hdr.setdefault("CTYPE2", "DEC--TAN")
            return WCS(hdr)
        # Roman wcsinfo shorthand: ra_ref, dec_ref, pixel_scale / cdelt, crpix.
        if "RA_REF" in upper and "DEC_REF" in upper:
            scale_deg = float(upper.get("PIXEL_SCALE", 0.11 / 3600.0))
            if scale_deg > 1e-3:  # arcsec -> deg
                scale_deg /= 3600.0
            hdr = fits.Header({
                "CTYPE1": "RA---TAN",
                "CTYPE2": "DEC--TAN",
                "CRVAL1": float(upper["RA_REF"]),
                "CRVAL2": float(upper["DEC_REF"]),
                "CRPIX1": float(upper.get("CRPIX1", upper.get("X_REF", 1.0))),
                "CRPIX2": float(upper.get("CRPIX2", upper.get("Y_REF", 1.0))),
                "CD1_1": float(upper.get("CD1_1", -scale_deg)),
                "CD1_2": float(upper.get("CD1_2", 0.0)),
                "CD2_1": float(upper.get("CD2_1", 0.0)),
                "CD2_2": float(upper.get("CD2_2", scale_deg)),
            })
            return WCS(hdr)
    return None


def read_asdf_plane_info(
    fs: fsspec.AbstractFileSystem,
    path: str,
    *,
    array_path: Sequence[str] = ("roman", "data"),
) -> MosaicPlaneInfo:
    """Range-read only ASDF YAML metadata + target block header (zero non-science block reads)."""
    file_size = int(fs.size(path))
    tree, tree_end = _read_asdf_yaml_tree(fs, path, file_size)

    # Walk array_path (default roman.data, falling back to top-level data).
    node: Any = tree
    for key in array_path:
        node = node.get(key) if isinstance(node, dict) else None
    if not isinstance(node, dict) or "source" not in node:
        node = tree.get("data")
    if not isinstance(node, dict) or "source" not in node:
        raise ValueError(f"ASDF science ndarray not found at {'.'.join(array_path)!r} or 'data' in {path!r}")

    source_idx = int(node["source"])
    shape = [int(dim) for dim in node["shape"]]
    if len(shape) < 2:
        raise ValueError(f"ASDF science array must be >=2D, got shape={shape} in {path!r}")
    height, width = shape[-2], shape[-1]
    dt_name = str(node["datatype"])
    if dt_name not in _ASDF_DATATYPES:
        raise ValueError(f"unsupported ASDF datatype {dt_name!r} in {path!r}")
    endian = "<" if str(node.get("byteorder", "little")) == "little" else ">"
    dtype = np.dtype(endian + _ASDF_DATATYPES[dt_name])
    array_offset = int(node.get("offset", 0))

    block_offset = _read_asdf_block_offset(fs, path, file_size, tree_end, source_idx)
    bhdr = bytes(fs.cat_file(path, start=block_offset, end=block_offset + 54))
    if len(bhdr) < 54 or bhdr[:4] != _ASDF_BLOCK_MAGIC:
        raise ValueError(f"invalid ASDF block header at byte {block_offset} in {path!r}")
    header_size = struct.unpack(">H", bhdr[4:6])[0]
    compression_raw = bhdr[10:14]
    used_size = struct.unpack(">Q", bhdr[22:30])[0]
    compression = None if compression_raw == b"\x00\x00\x00\x00" else compression_raw.decode("ascii").strip("\x00 ")

    roman_meta = tree.get("roman", {}).get("meta", {}) if isinstance(tree.get("roman"), dict) else tree.get("meta", {})
    phot = roman_meta.get("photometry", {}) if isinstance(roman_meta, dict) else {}
    magzero = float(phot["magzero"]) if isinstance(phot, dict) and "magzero" in phot else None
    wcs = _extract_asdf_wcs(tree)

    return MosaicPlaneInfo(
        width=width,
        height=height,
        dtype=dtype,
        data_offset=block_offset + 6 + header_size + array_offset,
        wcs=wcs,
        magzero=magzero,
        compressed_format=compression,
        compressed_size=int(used_size),
        extra_meta=roman_meta if isinstance(roman_meta, dict) else None,
    )


def read_asdf_science_strips(
    fs: fsspec.AbstractFileSystem,
    path: str,
    info: MosaicPlaneInfo,
    row_spans: Sequence[tuple[int, int]],
    *,
    cache: BoundedFileCache | None = None,
    cache_uri: str | None = None,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    max_concurrency: int = _DEFAULT_CONCURRENCY,
    max_gap_rows: int = _DEFAULT_MAX_GAP_ROWS,
) -> list[tuple[int, int, np.ndarray]]:
    """Range-read only the science array block (or uncompressed row strips) of an ASDF file."""
    if not row_spans:
        return []
    if info.compressed_format is None:
        return read_fits_science_strips(
            fs, path, info, row_spans,
            cache=cache, cache_uri=cache_uri,
            chunk_bytes=chunk_bytes, max_concurrency=max_concurrency,
            max_gap_rows=max_gap_rows,
        )
    assert info.compressed_size is not None
    raw = read_byte_range(
        fs, path, info.data_offset, info.data_offset + info.compressed_size,
        chunk_bytes=chunk_bytes, max_concurrency=max_concurrency,
        cache=cache, cache_uri=cache_uri,
    )
    codec = info.compressed_format.lower()
    if codec == "zlib":
        payload = zlib.decompress(raw)
    elif codec == "bzp2":
        payload = bz2.decompress(raw)
    elif codec == "lz4":
        import lz4.block

        expected = info.height * info.width * info.dtype.itemsize
        payload = lz4.block.decompress(raw, uncompressed_size=expected)
    else:
        raise ValueError(f"unsupported ASDF block compression {info.compressed_format!r} in {path!r}")
    plane = _decode_plane_buffer(payload, info.height, info.width, info.dtype)
    return [(0, info.height, plane)]


def read_mosaic_plane_info(
    fs: fsspec.AbstractFileSystem, path: str, *, array_path: Sequence[str] = ("roman", "data")
) -> MosaicPlaneInfo:
    if path.endswith(".asdf"):
        return read_asdf_plane_info(fs, path, array_path=array_path)
    return read_fits_plane_info(fs, path)


# -- cutout slicing and Euclid MER 3x3 NIR downsampling -----------------------


def downsample_flux_sum(
    raw: np.ndarray, valid: np.ndarray, factor: int
) -> tuple[np.ndarray, np.ndarray]:
    """Flux-conserving ``factor x factor`` block sum and propagated validity mask.

    For Euclid MER ``Y/J/H`` (resampled onto ``0.10"/pix``), ``factor=3`` sums
    3x3 subpixels into native ``0.30"/pix`` pixels so total flux is conserved and
    ``band_registry.rescale_factors`` preserves exact surface brightness. Any
    invalid subpixel invalidates the combined output pixel.
    """
    if factor == 1:
        return np.where(valid, raw, np.float32(0.0)).astype(np.float32, copy=False), ~valid
    h, w = raw.shape
    if h % factor or w % factor:
        raise ValueError(f"raw cutout shape {(h, w)} not divisible by downsample factor {factor}")
    oh, ow = h // factor, w // factor
    clean = np.where(valid, raw, np.float32(0.0)).astype(np.float32, copy=False)
    flux = clean.reshape(oh, factor, ow, factor).sum(axis=(1, 3), dtype=np.float32)
    fill_mask = ~valid.reshape(oh, factor, ow, factor).all(axis=(1, 3))
    flux = np.where(fill_mask, np.float32(0.0), flux)
    return flux, fill_mask


def _slice_band_from_strips(
    strips: Sequence[tuple[int, int, np.ndarray]],
    px: np.ndarray,
    py: np.ndarray,
    *,
    width: int,
    height: int,
    cutout_size: int,
    downsample: int,
    zp_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice ``(N, cutout_size, cutout_size)`` flux and ``fill_mask`` from loaded row strips."""
    raw_size = cutout_size * downsample
    half = raw_size // 2
    n = len(px)
    flux_out = np.zeros((n, cutout_size, cutout_size), dtype=np.float32)
    mask_out = np.ones((n, cutout_size, cutout_size), dtype=bool)
    ix = np.rint(px).astype(np.int64)
    iy = np.rint(py).astype(np.int64)

    for idx in range(n):
        x0, x1 = int(ix[idx]) - half, int(ix[idx]) - half + raw_size
        y0, y1 = int(iy[idx]) - half, int(iy[idx]) - half + raw_size
        # Find the strip covering [max(0, y0), min(height, y1)).
        cy0, cy1 = max(0, y0), min(height, y1)
        cx0, cx1 = max(0, x0), min(width, x1)
        if cy0 >= cy1 or cx0 >= cx1:
            continue
        strip_arr = None
        strip_y0 = 0
        for sy0, sy1, arr in strips:
            if sy0 <= cy0 and cy1 <= sy1:
                strip_arr = arr
                strip_y0 = sy0
                break
        if strip_arr is None:
            continue
        raw = np.zeros((raw_size, raw_size), dtype=np.float32)
        valid = np.zeros((raw_size, raw_size), dtype=bool)
        dy0, dx0 = cy0 - y0, cx0 - x0
        sub = strip_arr[cy0 - strip_y0 : cy1 - strip_y0, cx0:cx1]
        raw[dy0 : dy0 + (cy1 - cy0), dx0 : dx0 + (cx1 - cx0)] = sub
        valid[dy0 : dy0 + (cy1 - cy0), dx0 : dx0 + (cx1 - cx0)] = np.isfinite(sub) & (sub != 0.0)
        flux_i, mask_i = downsample_flux_sum(raw, valid, downsample)
        if zp_scale != 1.0:
            flux_i = flux_i * np.float32(zp_scale)
        flux_out[idx] = flux_i
        mask_out[idx] = mask_i
    return flux_out, mask_out


def _slice_band_streaming(
    fs: fsspec.AbstractFileSystem,
    path: str,
    info: MosaicPlaneInfo,
    px: np.ndarray,
    py: np.ndarray,
    *,
    cutout_size: int,
    downsample: int,
    zp_scale: float = 1.0,
    cache: BoundedFileCache | None = None,
    cache_uri: str | None = None,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    max_concurrency: int = _DEFAULT_CONCURRENCY,
    max_gap_rows: int = _DEFAULT_MAX_GAP_ROWS,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream uncompressed FITS/ASDF row windows in bounded RAM without overlapping reads."""
    raw_size = cutout_size * downsample
    half = raw_size // 2
    n = len(px)
    flux_out = np.zeros((n, cutout_size, cutout_size), dtype=np.float32)
    mask_out = np.ones((n, cutout_size, cutout_size), dtype=bool)
    if n == 0:
        return flux_out, mask_out

    iy = np.rint(py).astype(np.int64)
    cy0 = np.clip(iy - half, 0, info.height)
    cy1 = np.clip(iy - half + raw_size, 0, info.height)
    row_spans = [(int(a), int(b)) for a, b in zip(cy0, cy1, strict=True) if b > a]
    merged = merge_row_spans(row_spans, height=info.height, max_gap_rows=max_gap_rows)
    if not merged:
        return flux_out, mask_out

    row_bytes = info.width * info.dtype.itemsize
    window_bytes = max(chunk_bytes, 1) * max(max_concurrency, 1)
    window_rows = max(raw_size, window_bytes // max(row_bytes, 1))
    sliced = np.zeros(n, dtype=bool)

    for strip_y0, strip_y1 in merged:
        carry: np.ndarray | None = None
        carry_y0 = strip_y0
        pos = strip_y0
        while pos < strip_y1:
            next_pos = min(strip_y1, pos + window_rows)
            block = _read_decoded_row_block(
                fs, path, info, pos, next_pos,
                cache=cache, cache_uri=cache_uri,
                chunk_bytes=chunk_bytes, max_concurrency=max_concurrency,
            )
            if carry is not None:
                buf = np.concatenate((carry, block), axis=0)
                buf_y0, buf_y1 = carry_y0, next_pos
                del block
            else:
                buf = block
                buf_y0, buf_y1 = pos, next_pos
            ready = np.flatnonzero((~sliced) & (cy0 >= buf_y0) & (cy1 <= buf_y1) & (cy1 > cy0))
            if ready.size:
                sub_flux, sub_mask = _slice_band_from_strips(
                    [(buf_y0, buf_y1, buf)], px[ready], py[ready],
                    width=info.width, height=info.height,
                    cutout_size=cutout_size, downsample=downsample, zp_scale=zp_scale,
                )
                flux_out[ready] = sub_flux
                mask_out[ready] = sub_mask
                sliced[ready] = True
            if next_pos < strip_y1:
                keep_rows = min(raw_size, buf.shape[0])
                carry = buf[-keep_rows:].copy()
                carry_y0 = buf_y1 - keep_rows
            else:
                carry = None
            del buf
            pos = next_pos
    return flux_out, mask_out


def slice_mosaic_cutouts(
    band_uris: Mapping[str, str],
    ra: np.ndarray,
    dec: np.ndarray,
    *,
    cutout_size: int = 96,
    downsample_map: Mapping[str, int] | None = None,
    storage_options: Mapping[str, Any] | None = None,
    cache: BoundedFileCache | None = None,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    max_concurrency: int = _DEFAULT_CONCURRENCY,
    max_gap_rows: int = _DEFAULT_MAX_GAP_ROWS,
    min_valid_fraction: float = 0.5,
    array_path: Sequence[str] = ("roman", "data"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Fetch only required science strips for ``band_uris`` and slice ``96x96`` cutouts.

    Returns ``(kept_indices, flux[K, C, S, S], fill_mask[K, C, S, S], bands)``.
    """
    bands = list(band_uris.keys())
    if not bands or len(ra) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, len(bands), cutout_size, cutout_size), dtype=np.float32),
            np.empty((0, len(bands), cutout_size, cutout_size), dtype=bool),
            bands,
        )
    ra_arr = np.asarray(ra, dtype=np.float64)
    dec_arr = np.asarray(dec, dtype=np.float64)
    ds_map = dict(EUCLID_MER_DOWNSAMPLE)
    if downsample_map:
        ds_map.update(downsample_map)

    n = len(ra_arr)
    flux_cube = np.zeros((n, len(bands), cutout_size, cutout_size), dtype=np.float32)
    mask_cube = np.ones((n, len(bands), cutout_size, cutout_size), dtype=bool)
    in_bounds = np.ones(n, dtype=bool)

    for b_idx, band in enumerate(bands):
        uri = band_uris[band]
        ds = int(ds_map.get(band, 1))
        fs, path = open_fs_and_path(uri, storage_options)
        strips: list[tuple[int, int, np.ndarray]] | None = None
        if path.endswith(".gz"):
            info, plane = read_gzip_fits_plane(fs, path, cache=cache, cache_uri=uri)
            strips = [(0, info.height, plane)]
        else:
            info = read_mosaic_plane_info(fs, path, array_path=array_path)
            if info.wcs is None:
                raise ValueError(f"mosaic {uri!r} has no readable sky WCS")

        px, py = info.wcs.world_to_pixel_values(ra_arr, dec_arr)
        px = np.asarray(px, dtype=np.float64)
        py = np.asarray(py, dtype=np.float64)
        in_bounds &= np.isfinite(px) & np.isfinite(py) & (px >= 0) & (px < info.width) & (py >= 0) & (py < info.height)
        if not in_bounds.any():
            continue

        zp_scale = 1.0
        if info.magzero is not None and band in BAND_REGISTRY:
            registry_zp = BAND_REGISTRY[band][0]
            if abs(info.magzero - registry_zp) > 1e-6:
                zp_scale = 10.0 ** ((registry_zp - info.magzero) / 2.5)

        active_idx = np.flatnonzero(in_bounds)
        if strips is not None:
            band_flux, band_mask = _slice_band_from_strips(
                strips, px[active_idx], py[active_idx],
                width=info.width, height=info.height,
                cutout_size=cutout_size, downsample=ds, zp_scale=zp_scale,
            )
            del strips
        elif path.endswith(".asdf") and info.compressed_format is not None:
            half = (cutout_size * ds) // 2
            iy = np.rint(py[active_idx]).astype(np.int64)
            row_spans = [(int(y) - half, int(y) - half + cutout_size * ds) for y in iy]
            asdf_strips = read_asdf_science_strips(
                fs, path, info, row_spans,
                cache=cache, cache_uri=uri, chunk_bytes=chunk_bytes,
                max_concurrency=max_concurrency, max_gap_rows=max_gap_rows,
            )
            band_flux, band_mask = _slice_band_from_strips(
                asdf_strips, px[active_idx], py[active_idx],
                width=info.width, height=info.height,
                cutout_size=cutout_size, downsample=ds, zp_scale=zp_scale,
            )
            del asdf_strips
        else:
            band_flux, band_mask = _slice_band_streaming(
                fs, path, info, px[active_idx], py[active_idx],
                cutout_size=cutout_size, downsample=ds, zp_scale=zp_scale,
                cache=cache, cache_uri=uri, chunk_bytes=chunk_bytes,
                max_concurrency=max_concurrency, max_gap_rows=max_gap_rows,
            )
        flux_cube[active_idx, b_idx] = band_flux
        mask_cube[active_idx, b_idx] = band_mask

    # Keep objects inside footprint with at least min_valid_fraction valid pixels in every band.
    valid_frac = (~mask_cube).mean(axis=(-2, -1))  # (N, C)
    keep = in_bounds & (valid_frac >= min_valid_fraction).all(axis=1)
    kept_idx = np.flatnonzero(keep)
    return kept_idx, flux_cube[kept_idx], mask_cube[kept_idx], bands


# -- tile path resolution (Euclid DR1 MER + generic template) -----------------


class TileMosaicResolver:
    """Resolve ``(tile_id, bands) -> {band: uri}`` for Euclid DR1 MER or template layouts."""

    def __init__(
        self,
        root: str,
        *,
        layout: str = "euclid_mer",
        path_template: str | None = None,
        storage_options: Mapping[str, Any] | None = None,
    ):
        self.root = root.rstrip("/")
        self.layout = layout
        self.path_template = path_template
        self.storage_options = dict(storage_options) if storage_options else None
        self._cache: dict[tuple[str, tuple[str, ...]], dict[str, str]] = {}
        self._lock = threading.Lock()

    def resolve(self, tile_id: Any, bands: Sequence[str]) -> dict[str, str]:
        tid = str(int(tile_id)) if isinstance(tile_id, (int, np.integer, float)) and float(tile_id).is_integer() else str(tile_id)
        key = (tid, tuple(bands))
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        if self.layout == "template":
            if not self.path_template:
                raise ValueError("mosaic.path_template is required for layout='template'")
            resolved = {
                band: self.path_template.format(root=self.root, tileid=tid, band=band)
                for band in bands
            }
        elif self.layout == "euclid_mer":
            fs, root_path = open_fs_and_path(self.root, self.storage_options)
            scheme = self.root.split("://", 1)[0] + "://" if "://" in self.root else ""
            subdirs_needed = {_EUCLID_MER_PATTERNS[b][0] for b in bands if b in _EUCLID_MER_PATTERNS}
            listings: dict[str, list[str]] = {}
            for sub in sorted(subdirs_needed):
                sub_path = f"{root_path.rstrip('/')}/{tid}/{sub}"
                try:
                    listings[sub] = [str(p) for p in fs.ls(sub_path, detail=False)]
                except FileNotFoundError:
                    listings[sub] = []
            resolved = {}
            for band in bands:
                if band not in _EUCLID_MER_PATTERNS:
                    raise ValueError(f"unsupported Euclid MER band {band!r}")
                sub, pattern = _EUCLID_MER_PATTERNS[band]
                matches = [
                    p for p in listings.get(sub, ())
                    if pattern in p and p.endswith(".fits")
                ]
                if not matches:
                    raise FileNotFoundError(
                        f"missing Euclid MER mosaic for tile={tid} band={band!r} under {self.root}/{tid}/{sub}"
                    )
                chosen = sorted(matches)[-1]
                resolved[band] = chosen if "://" in chosen or not scheme else f"{scheme}{chosen.lstrip('/')}"
        else:
            raise ValueError(f"unsupported mosaic layout {self.layout!r}")
        with self._lock:
            self._cache[key] = resolved
        return resolved


# -- async multi-tile cutout shuffle ring -------------------------------------


class TileShuffleRing:
    """Async tile fetcher + ``ring_tiles`` in-RAM cutout shuffle ring.

    Prefetches up to ``prefetch_tiles`` sky tiles on background threads while
    popping uniformly decorrelated cutouts across up to ``ring_tiles`` active
    tiles in RAM, keeping steady-state loader stalls near zero.
    """

    def __init__(
        self,
        tile_tasks: Iterator[tuple[Any, Any]],
        fetch_fn: Callable[[Any, Any], list[dict]],
        *,
        ring_tiles: int = 4,
        prefetch_tiles: int = 2,
        min_initial_tiles: int | None = None,
        seed: int = 0,
    ):
        if ring_tiles < 1:
            raise ValueError("ring_tiles must be >= 1")
        if prefetch_tiles < 1:
            raise ValueError("prefetch_tiles must be >= 1")
        self._tasks = tile_tasks
        self._fetch_fn = fetch_fn
        self._ring_tiles = ring_tiles
        self._prefetch_tiles = prefetch_tiles
        self._min_initial = ring_tiles if min_initial_tiles is None else max(1, min(min_initial_tiles, ring_tiles))
        self._rng = np.random.default_rng(seed)
        self._pool = ThreadPoolExecutor(max_workers=prefetch_tiles, thread_name_prefix="tile-prefetch")
        self._in_flight: list[Future[list[dict]]] = []
        self._ring: list[list[dict]] = []
        self._exhausted = False
        self._started = False
        self._closed = False

    def _submit_up_to_capacity(self) -> None:
        capacity = self._ring_tiles + self._prefetch_tiles
        while not self._exhausted and len(self._ring) + len(self._in_flight) < capacity:
            try:
                tile_id, payload = next(self._tasks)
            except StopIteration:
                self._exhausted = True
                break
            self._in_flight.append(self._pool.submit(self._fetch_fn, tile_id, payload))

    def _drain_ready(self, *, block: bool = False) -> None:
        if not self._in_flight:
            return
        if block:
            done, _ = wait(self._in_flight, return_when="FIRST_COMPLETED")
        else:
            done = {fut for fut in self._in_flight if fut.done()}
        if not done:
            return
        remaining: list[Future[list[dict]]] = []
        for fut in self._in_flight:
            if fut in done:
                records = fut.result()
                if records:
                    self._ring.append(records)
            else:
                remaining.append(fut)
        self._in_flight = remaining

    def _prime(self) -> None:
        self._started = True
        self._submit_up_to_capacity()
        while len(self._ring) < self._min_initial and self._in_flight:
            self._drain_ready(block=True)
            self._submit_up_to_capacity()

    def __iter__(self) -> Iterator[dict]:
        return self

    def __next__(self) -> dict:
        if self._closed:
            raise StopIteration
        if not self._started:
            self._prime()
        while True:
            self._drain_ready(block=False)
            self._submit_up_to_capacity()
            if self._ring:
                # Choose an active tile proportional to remaining cutouts, then O(1) swap-pop.
                counts = np.fromiter((len(bucket) for bucket in self._ring), dtype=np.int64, count=len(self._ring))
                pick = int(self._rng.integers(0, int(counts.sum())))
                tile_idx = int(np.searchsorted(counts.cumsum(), pick, side="right"))
                bucket = self._ring[tile_idx]
                item_idx = int(self._rng.integers(0, len(bucket)))
                bucket[item_idx], bucket[-1] = bucket[-1], bucket[item_idx]
                record = bucket.pop()
                if not bucket:
                    self._ring.pop(tile_idx)
                    self._submit_up_to_capacity()
                return record
            if not self._in_flight:
                self.close()
                raise StopIteration
            self._drain_ready(block=True)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            for fut in self._in_flight:
                fut.cancel()
            self._in_flight.clear()
            self._ring.clear()
            self._pool.shutdown(wait=False, cancel_futures=True)


# -- mosaic config validation -------------------------------------------------


_MOSAIC_ALLOWED_KEYS = frozenset({
    "root", "layout", "path_template", "bands", "cutout_size", "downsample",
    "ring_tiles", "prefetch_tiles", "min_initial_tiles", "draw_size",
    "max_objects_per_tile", "min_valid_fraction", "tile_column",
    "ra_column", "dec_column", "quality_filter", "cache_dir",
    "cache_max_bytes", "chunk_bytes", "max_concurrency", "max_gap_rows",
    "array_path",
})


def normalize_mosaic_config(raw: Any, decoder: str) -> dict[str, Any]:
    """Validate and fill defaults for a catalog entry's ``mosaic`` configuration."""
    if not isinstance(raw, dict) or set(raw) - _MOSAIC_ALLOWED_KEYS:
        raise ValueError("catalog mosaic config has unknown fields or is not a mapping")
    root = raw.get("root")
    if not isinstance(root, str) or not root.strip():
        raise ValueError("mosaic.root must be a nonempty URI or local path")
    default_layout = "euclid_mer" if decoder == "euclid_mer_mosaic" else "template"
    default_bands = list(EUCLID_MER_BANDS) if decoder == "euclid_mer_mosaic" else []
    layout = raw.get("layout", default_layout)
    if layout not in ("euclid_mer", "template"):
        raise ValueError(f"mosaic.layout must be 'euclid_mer' or 'template', got {layout!r}")
    if layout == "template" and not (isinstance(raw.get("path_template"), str) and raw["path_template"]):
        raise ValueError("mosaic.path_template is required when mosaic.layout == 'template'")
    bands = list(raw.get("bands", default_bands))
    if not bands or not all(isinstance(b, str) and b in BAND_REGISTRY for b in bands):
        raise ValueError(f"mosaic.bands must name registered physical bands, got {bands!r}")
    cutout_size = raw.get("cutout_size", 96)
    if type(cutout_size) is not int or cutout_size < 8 or cutout_size % 2:
        raise ValueError("mosaic.cutout_size must be an even integer >= 8")
    downsample = dict(EUCLID_MER_DOWNSAMPLE if decoder == "euclid_mer_mosaic" else {})
    if "downsample" in raw:
        if not isinstance(raw["downsample"], dict) or any(
            type(v) is not int or v < 1 for v in raw["downsample"].values()
        ):
            raise ValueError("mosaic.downsample must map band names to positive integers")
        downsample.update(raw["downsample"])
    for key, minimum in (
        ("ring_tiles", 1), ("prefetch_tiles", 1), ("draw_size", 1),
        ("chunk_bytes", 1), ("max_concurrency", 1),
    ):
        val = raw.get(key)
        if val is not None and (type(val) is not int or val < minimum):
            raise ValueError(f"mosaic.{key} must be an integer >= {minimum}")
    for key in ("min_initial_tiles", "max_objects_per_tile"):
        val = raw.get(key)
        if val is not None and (type(val) is not int or val < 1):
            raise ValueError(f"mosaic.{key} must be a positive integer when set")
    min_valid = raw.get("min_valid_fraction", 0.5)
    if type(min_valid) not in (int, float) or not (0.0 <= float(min_valid) <= 1.0):
        raise ValueError("mosaic.min_valid_fraction must be in [0, 1]")
    cache_dir = raw.get("cache_dir")
    cache_max_bytes = raw.get("cache_max_bytes", 0)
    if cache_dir is not None:
        if not isinstance(cache_dir, (str, Path)) or not str(cache_dir):
            raise ValueError("mosaic.cache_dir must be a nonempty path string")
        if type(cache_max_bytes) is not int or cache_max_bytes < 1:
            raise ValueError("mosaic.cache_max_bytes must be a positive integer when cache_dir is set")
    return {
        "root": root,
        "layout": layout,
        "path_template": raw.get("path_template"),
        "bands": bands,
        "cutout_size": cutout_size,
        "downsample": downsample,
        "ring_tiles": raw.get("ring_tiles", 4),
        "prefetch_tiles": raw.get("prefetch_tiles", 1),
        "min_initial_tiles": raw.get("min_initial_tiles"),
        "draw_size": raw.get("draw_size", 224),
        "max_objects_per_tile": raw.get("max_objects_per_tile"),
        "min_valid_fraction": float(min_valid),
        "tile_column": raw.get("tile_column", "tileid"),
        "ra_column": raw.get("ra_column", "ra"),
        "dec_column": raw.get("dec_column", "dec"),
        "quality_filter": raw.get("quality_filter", decoder == "euclid_mer_mosaic"),
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "cache_max_bytes": cache_max_bytes,
        "chunk_bytes": raw.get("chunk_bytes", _DEFAULT_CHUNK_BYTES),
        "max_concurrency": raw.get("max_concurrency", _DEFAULT_CONCURRENCY),
        "max_gap_rows": raw.get("max_gap_rows", _DEFAULT_MAX_GAP_ROWS),
        "array_path": tuple(raw.get("array_path", ("roman", "data"))),
    }
