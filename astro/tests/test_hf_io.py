"""Tests for HfFileSystem transport hygiene and bounded concurrent range reads."""

from __future__ import annotations

import os
import threading
import time

import fsspec
import nested_pandas as npd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from fsspec.implementations.memory import MemoryFileSystem
from fsspec.spec import AbstractBufferedFile
from huggingface_hub import HfFileSystem
from huggingface_hub.hf_file_system import HfFileSystemFile
from pandas.testing import assert_frame_equal

from astropt3.data import hf_io
from astropt3.data.hf_io import (
    DEFAULT_HF_DOWNLOAD_TIMEOUT,
    _CoalescedReadUnsupported,
    _read_coalesced_parquet_to_nestedframe,
    disable_hf_cat_readahead,
    enable_hf_coalesced_parquet_reads,
    enable_hf_concurrent_ranges,
    enable_hf_resolved_url_cache,
    enable_hf_thread_local_sessions,
    set_default_hf_download_timeout,
)


class _RecordingFile(AbstractBufferedFile):
    def __init__(self, fs, path, payload: bytes, **kwargs):
        self._payload = payload
        super().__init__(fs, path, size=len(payload), **kwargs)

    def _fetch_range(self, start: int, end: int) -> bytes:
        self.fs.fetches.append((start, end))
        return self._payload[start:end]


class _FakeHfFS(HfFileSystem):
    def __init__(self, payload: bytes, **kwargs):
        super().__init__(**kwargs)
        self._payload = payload
        self.fetches: list[tuple[int, int]] = []
        self.open_kwargs: list[dict] = []

    def _open(self, path, mode="rb", **kwargs):
        self.open_kwargs.append(dict(kwargs))
        return _RecordingFile(self, path, self._payload, **kwargs)


def test_disable_hf_cat_readahead_fetches_exact_range(monkeypatch):
    original = getattr(HfFileSystem.cat_file, "__wrapped__", HfFileSystem.cat_file)
    monkeypatch.setattr(HfFileSystem, "cat_file", original)

    payload = bytes(range(256)) * (40 * 1024)  # 10 MiB
    before = _FakeHfFS(payload, skip_instance_cache=True)
    assert before.cat_file("datasets/org/repo/data.parquet", start=128, end=1128) == payload[128:1128]
    assert before.fetches == [(128, 1128 + 5 * 1024 * 1024)]

    disable_hf_cat_readahead()
    wrapped = HfFileSystem.cat_file
    disable_hf_cat_readahead()
    assert HfFileSystem.cat_file is wrapped  # idempotent

    after = _FakeHfFS(payload, skip_instance_cache=True)
    assert after.cat_file("datasets/org/repo/data.parquet", start=128, end=1128) == payload[128:1128]
    assert after.fetches == [(128, 1128)]
    assert after.open_kwargs[-1]["cache_type"] == "none"

    after.fetches.clear()
    assert after.cat_file("datasets/org/repo/data.parquet", start=-256) == payload[-256:]
    assert after.fetches == [(len(payload) - 256, len(payload))]

    after.open_kwargs.clear()
    after.cat_file("datasets/org/repo/data.parquet", start=0, end=64, cache_type="bytes")
    assert after.open_kwargs[-1]["cache_type"] == "bytes"
    after.cat_file("datasets/org/repo/data.parquet")
    assert "cache_type" not in after.open_kwargs[-1]


def _reset_hf_sessions(monkeypatch) -> None:
    import sys
    import types
    import huggingface_hub.utils._http as hf_http

    cur_get = hf_http.get_session
    cur_close = hf_http.close_session
    orig_get = getattr(cur_get, "__wrapped__", cur_get)
    orig_close = getattr(cur_close, "__wrapped__", cur_close)
    for mod in list(sys.modules.values()):
        if not isinstance(mod, types.ModuleType):
            continue
        d = mod.__dict__
        get_val = d.get("get_session")
        if get_val is cur_get or get_val is orig_get:
            monkeypatch.setattr(mod, "get_session", orig_get)
        close_val = d.get("close_session")
        if close_val is cur_close or close_val is orig_close:
            monkeypatch.setattr(mod, "close_session", orig_close)
    monkeypatch.setattr(hf_http, "_GLOBAL_CLIENT", None)
    monkeypatch.setattr(hf_http, "_GLOBAL_CLIENT_FACTORY", hf_http._GLOBAL_CLIENT_FACTORY)
    hf_io._session_local.session = None


def test_concurrent_cat_ranges_and_chunked_fetch_range(monkeypatch):
    import huggingface_hub.constants as hf_constants
    import huggingface_hub.utils._http as hf_http

    _reset_hf_sessions(monkeypatch)
    assert not getattr(hf_http.get_session, "_astropt3_thread_local_session", False)

    orig_cat_file = getattr(HfFileSystem.cat_file, "__wrapped__", HfFileSystem.cat_file)
    orig_cat_ranges = getattr(HfFileSystem.cat_ranges, "__wrapped__", HfFileSystem.cat_ranges)
    orig_fetch = HfFileSystemFile._fetch_range
    monkeypatch.setattr(HfFileSystem, "cat_file", orig_cat_file)
    monkeypatch.setattr(HfFileSystem, "cat_ranges", orig_cat_ranges)
    monkeypatch.delenv("HF_HUB_DOWNLOAD_TIMEOUT", raising=False)
    monkeypatch.setattr(hf_constants, "HF_HUB_DOWNLOAD_TIMEOUT", 10)

    payload = bytes(range(256)) * 4096  # 1 MiB
    calls: list[tuple[int, int]] = []
    active = 0
    max_active = 0
    lock = threading.Lock()

    def fake_base_fetch(self, start: int, end: int) -> bytes:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            calls.append((start, end))
        time.sleep(0.02)
        with lock:
            active -= 1
        return payload[start:end]

    monkeypatch.setattr(HfFileSystemFile, "_fetch_range", fake_base_fetch)
    enable_hf_concurrent_ranges(chunk_bytes=256 * 1024)
    assert hf_constants.HF_HUB_DOWNLOAD_TIMEOUT == DEFAULT_HF_DOWNLOAD_TIMEOUT
    assert getattr(hf_http.get_session, "_astropt3_thread_local_session", False)

    # 1) Large single _fetch_range splits into 4 concurrent 256 KiB sub-ranges.
    dummy_file = object.__new__(HfFileSystemFile)
    got = HfFileSystemFile._fetch_range(dummy_file, 0, len(payload))
    assert got == payload
    assert sorted(calls) == [(i * 256 * 1024, (i + 1) * 256 * 1024) for i in range(4)]
    assert max_active >= 2

    # 2) cat_ranges executes multiple ranges concurrently and returns results in order.
    fs = _FakeHfFS(payload, skip_instance_cache=True)
    orig_open = fs._open

    def slow_open(path, mode="rb", **kwargs):
        f = orig_open(path, mode=mode, **kwargs)
        orig_f_fetch = f._fetch_range

        def timed(s, e):
            time.sleep(0.02)
            return orig_f_fetch(s, e)

        f._fetch_range = timed
        return f

    fs._open = slow_open
    starts = [0, 1000, 2000, 3000]
    ends = [500, 1500, 2500, 3500]
    results = fs.cat_ranges(["p"] * 4, starts, ends)
    assert results == [payload[s:e] for s, e in zip(starts, ends)]
    assert sorted(fs.fetches) == list(zip(starts, ends))

    # Restore class method after test.
    monkeypatch.setattr(HfFileSystemFile, "_fetch_range", orig_fetch)


# TODO(upstream): Delete the two coalesced-Parquet workaround tests below once
# lincc-frameworks/nested-pandas#586 and #589 are merged, released, and required.
def test_coalesced_parquet_prunes_leaves_and_row_groups(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    size = 1000
    nested = pa.StructArray.from_arrays(
        [pa.array(list(rng.random((size, 80)))) for _ in range(3)],
        names=["flux", "ivar", "lam"],
        mask=pa.array(np.arange(size) == 205),
    )
    table = pa.Table.from_pandas(
        pd.DataFrame({"a": rng.random(size)}, index=pd.Index(np.arange(size, dtype=np.int64), name="_healpix_29"))
    ).append_column("nested", nested)
    pq_path = tmp_path / "part.parquet"
    pq.write_table(table, pq_path, row_group_size=100)
    file_bytes = pq_path.stat().st_size

    fs = fsspec.filesystem("memory")
    mpath = f"/{tmp_path.name}/part.parquet"
    fs.put_file(str(pq_path), mpath)
    try:
        sizes: list[int] = []
        orig_cat = MemoryFileSystem.cat_file

        def counting_cat(self, *args, **kwargs):
            data = orig_cat(self, *args, **kwargs)
            sizes.append(len(data))
            return data

        monkeypatch.setattr(MemoryFileSystem, "cat_file", counting_cat)

        # 1) Dotted struct leaves (out of file order) + DNF row-group filter + differing schema metadata.
        filters = [[("_healpix_29", ">=", 200), ("_healpix_29", "<", 300)]]
        cols = ["_healpix_29", "nested.lam", "a", "nested.flux"]
        schema_no_meta = pq.read_schema(pq_path).remove_metadata()
        expected = npd.read_parquet(pq_path, columns=cols, filters=filters, schema=schema_no_meta)
        got = _read_coalesced_parquet_to_nestedframe(
            fs, mpath, columns=cols, filters=filters, schema=schema_no_meta
        )
        assert_frame_equal(got, expected)
        # 1 of 10 row groups × 2 of 3 struct leaves => well under 25% of file bytes.
        assert 0 < sum(sizes) < 0.25 * file_bytes

        # 2) Whole-struct filtered read prunes row groups on the wire (e.g. galaxies-with-hats).
        sizes.clear()
        expected_whole = npd.read_parquet(pq_path, columns=["_healpix_29", "nested"], filters=filters)
        got_whole = _read_coalesced_parquet_to_nestedframe(
            fs, mpath, columns=["_healpix_29", "nested"], filters=filters
        )
        assert_frame_equal(got_whole, expected_whole)
        assert 0 < sum(sizes) < 0.25 * file_bytes

        # 3) Empty row-group selection fetches footer only and returns exact empty schema.
        sizes.clear()
        empty_filters = [[("_healpix_29", ">=", 99999), ("_healpix_29", "<", 100000)]]
        got_empty = _read_coalesced_parquet_to_nestedframe(
            fs, mpath, columns=["_healpix_29", "nested.flux"], filters=empty_filters
        )
        assert len(got_empty) == 0
        assert list(got_empty.columns) == ["nested"]
        assert got_empty.index.name == "_healpix_29"
        assert len(sizes) == 1 and sizes[0] <= 256_000  # single footer read, zero data ranges

        # 4) Unsupported options raise _CoalescedReadUnsupported for clean fallback.
        with pytest.raises(_CoalescedReadUnsupported):
            _read_coalesced_parquet_to_nestedframe(
                fs, mpath, columns=["_healpix_29", "nested.flux"], filters=pc.field("_healpix_29") < 5
            )
    finally:
        fs.rm(mpath)


def test_enable_hf_coalesced_parquet_reads_routes_only_hf_single_files(tmp_path, monkeypatch):
    import hats.io.file_io as hats_file_io_pkg
    import hats.io.file_io.file_io as hats_file_io_mod

    orig_fn = getattr(
        hats_file_io_mod.read_parquet_file_to_pandas,
        "__wrapped__",
        hats_file_io_mod.read_parquet_file_to_pandas,
    )
    monkeypatch.setattr(hats_file_io_mod, "read_parquet_file_to_pandas", orig_fn)
    monkeypatch.setattr(hats_file_io_pkg, "read_parquet_file_to_pandas", orig_fn)

    rng = np.random.default_rng(11)
    nested = pa.StructArray.from_arrays(
        [pa.array(list(rng.random((20, 10)))) for _ in range(2)], names=["flux", "ivar"]
    )
    pq_path = tmp_path / "hf_part.parquet"
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"a": rng.random(20)}, index=pd.Index(np.arange(20), name="_healpix_29")))
        .append_column("nested", nested),
        pq_path,
    )
    payload = pq_path.read_bytes()
    fake_fs = _FakeHfFS(payload, skip_instance_cache=True)
    fake_fs.size = lambda _p: len(payload)

    class _FakeHfUPath:
        protocol = "hf"
        path = "datasets/org/repo/Npix=0.parquet"
        fs = fake_fs

    fallback_calls = []

    def spy_orig(fp, is_dir=None, **kwargs):
        fallback_calls.append((fp, is_dir))
        return orig_fn(fp, is_dir=is_dir, **kwargs)

    monkeypatch.setattr(hats_file_io_mod, "read_parquet_file_to_pandas", spy_orig)
    monkeypatch.setattr(hats_file_io_pkg, "read_parquet_file_to_pandas", spy_orig)

    enable_hf_coalesced_parquet_reads()
    wrapped = hats_file_io_mod.read_parquet_file_to_pandas
    enable_hf_coalesced_parquet_reads()
    assert hats_file_io_mod.read_parquet_file_to_pandas is wrapped  # idempotent
    assert hats_file_io_pkg.read_parquet_file_to_pandas is wrapped

    # Local files still route to the original reader untouched.
    local_nf = hats_file_io_mod.read_parquet_file_to_pandas(
        pq_path, is_dir=False, columns=["_healpix_29", "nested.flux"]
    )
    assert len(fallback_calls) == 1

    # hf:// single files take the coalesced path without calling fallback.
    monkeypatch.setattr(hats_file_io_mod, "get_upath", lambda _fp: _FakeHfUPath())
    hf_nf = hats_file_io_mod.read_parquet_file_to_pandas(
        "hf://datasets/org/repo/Npix=0.parquet",
        is_dir=False,
        columns=["_healpix_29", "nested.flux"],
    )
    assert len(fallback_calls) == 1
    assert_frame_equal(hf_nf, local_nf)
    assert len(fake_fs.fetches) > 0

    # Restore original function after test.
    monkeypatch.setattr(hats_file_io_mod, "read_parquet_file_to_pandas", orig_fn)
    monkeypatch.setattr(hats_file_io_pkg, "read_parquet_file_to_pandas", orig_fn)


def test_resolved_url_cache_reuses_signed_cdn_strips_auth_and_recovers_on_403(monkeypatch):
    import huggingface_hub.hf_file_system as hf_fs_mod

    orig_backoff = getattr(hf_fs_mod.http_backoff, "__wrapped__", hf_fs_mod.http_backoff)
    monkeypatch.setattr(hf_fs_mod, "http_backoff", orig_backoff)
    hf_io._url_cache.clear()

    sha = "a" * 40
    pinned_url = f"https://huggingface.co/datasets/org/repo/resolve/{sha}/part.parquet"
    mutable_url = "https://huggingface.co/datasets/org/repo/resolve/main/part.parquet"
    future_exp = int(time.time()) + 3600
    cdn_v1 = f"https://us.aws.cdn.hf.co/xet/blob1?Expires={future_exp}&Signature=v1"
    cdn_v2 = f"https://us.aws.cdn.hf.co/xet/blob1?Expires={future_exp + 600}&Signature=v2"
    cdn_short = f"https://us.aws.cdn.hf.co/xet/short?Expires={int(time.time()) + 60}"
    calls: list[tuple[str, dict]] = []
    state = {"cdn_v1_status": 206, "redirect_target": cdn_v1}

    class _Resp:
        def __init__(self, status_code: int, url: str, history: list, content: bytes = b"ok"):
            self.status_code = status_code
            self.url = url
            self.history = history
            self.content = content

    def fake_backoff(method, url, *args, **kwargs):
        headers = dict(kwargs.get("headers") or {})
        calls.append((url, headers))
        if url == pinned_url:
            assert headers.get("Authorization") == "Bearer hf_secret"
            return _Resp(206, state["redirect_target"], history=[object()], content=b"hub")
        if url == mutable_url:
            return _Resp(206, cdn_v1, history=[object()], content=b"mutable")
        if url == cdn_v1:
            assert not any(k.lower() == "authorization" for k in headers)
            return _Resp(state["cdn_v1_status"], cdn_v1, history=[], content=b"cdn1")
        if url == cdn_v2:
            assert not any(k.lower() == "authorization" for k in headers)
            if err := state.get("cdn_v2_raise"):
                raise err
            return _Resp(206, cdn_v2, history=[], content=b"cdn2")
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(hf_fs_mod, "http_backoff", fake_backoff)
    enable_hf_resolved_url_cache()
    wrapped = hf_fs_mod.http_backoff
    enable_hf_resolved_url_cache()
    assert hf_fs_mod.http_backoff is wrapped  # idempotent

    hdrs = {"range": "bytes=0-15", "Authorization": "Bearer hf_secret"}
    # 1) Cold pinned GET hits Hub and caches the signed CDN URL.
    assert hf_fs_mod.http_backoff("GET", pinned_url, headers=hdrs).content == b"hub"
    # 2) Subsequent range GETs bypass Hub and strip Authorization.
    assert hf_fs_mod.http_backoff("GET", pinned_url, headers={"range": "bytes=16-31", "Authorization": "Bearer hf_secret"}).content == b"cdn1"
    assert [u for u, _ in calls] == [pinned_url, cdn_v1]

    # 3) Expired/revoked CDN URL (403) evicts cache and falls back to Hub with auth restored.
    calls.clear()
    state["cdn_v1_status"] = 403
    state["redirect_target"] = cdn_v2
    assert hf_fs_mod.http_backoff("GET", pinned_url, headers=hdrs).content == b"hub"
    assert [u for u, _ in calls] == [cdn_v1, pinned_url]
    # Next call uses the refreshed v2 CDN URL.
    calls.clear()
    assert hf_fs_mod.http_backoff("GET", pinned_url, headers=hdrs).content == b"cdn2"
    assert [u for u, _ in calls] == [cdn_v2]

    # 3b) Transport/timeout exception on cached CDN evicts cache so next call re-resolves via Hub.
    calls.clear()
    state["cdn_v2_raise"] = TimeoutError("read timed out")
    with pytest.raises(TimeoutError, match="read timed out"):
        hf_fs_mod.http_backoff("GET", pinned_url, headers=hdrs)
    assert [u for u, _ in calls] == [cdn_v2]
    calls.clear()
    state["cdn_v2_raise"] = None
    assert hf_fs_mod.http_backoff("GET", pinned_url, headers=hdrs).content == b"hub"
    assert [u for u, _ in calls] == [pinned_url]

    # 4) Mutable refs (@main) and near-expiry signatures are never cached.
    calls.clear()
    hf_fs_mod.http_backoff("GET", mutable_url, headers=hdrs)
    hf_fs_mod.http_backoff("GET", mutable_url, headers=hdrs)
    assert [u for u, _ in calls] == [mutable_url, mutable_url]

    hf_io._url_cache.clear()
    calls.clear()
    state["redirect_target"] = cdn_short
    hf_fs_mod.http_backoff("GET", pinned_url, headers=hdrs)
    hf_fs_mod.http_backoff("GET", pinned_url, headers=hdrs)
    assert [u for u, _ in calls] == [pinned_url, pinned_url]

    hf_io._url_cache.clear()
    monkeypatch.setattr(hf_fs_mod, "http_backoff", orig_backoff)


def test_set_default_hf_download_timeout_respects_caller_override(monkeypatch):
    import huggingface_hub.constants as hf_constants

    monkeypatch.delenv("HF_HUB_DOWNLOAD_TIMEOUT", raising=False)
    monkeypatch.setattr(hf_constants, "HF_HUB_DOWNLOAD_TIMEOUT", 10)

    set_default_hf_download_timeout()
    assert os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] == str(DEFAULT_HF_DOWNLOAD_TIMEOUT)
    assert hf_constants.HF_HUB_DOWNLOAD_TIMEOUT == DEFAULT_HF_DOWNLOAD_TIMEOUT == 60

    # Empty env string behaves like unset.
    monkeypatch.setenv("HF_HUB_DOWNLOAD_TIMEOUT", "")
    monkeypatch.setattr(hf_constants, "HF_HUB_DOWNLOAD_TIMEOUT", 10)
    set_default_hf_download_timeout()
    assert os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] == "60"
    assert hf_constants.HF_HUB_DOWNLOAD_TIMEOUT == 60

    # Explicit caller override is preserved.
    monkeypatch.setenv("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    monkeypatch.setattr(hf_constants, "HF_HUB_DOWNLOAD_TIMEOUT", 120)
    set_default_hf_download_timeout()
    assert os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] == "120"
    assert hf_constants.HF_HUB_DOWNLOAD_TIMEOUT == 120


def test_thread_local_hf_sessions_isolate_close_on_connect_error(monkeypatch):
    import huggingface_hub.utils._http as hf_http
    import transformers.utils.hub as transformers_hub

    httpx_mod = getattr(hf_http, "httpx2", None) or getattr(hf_http, "httpx", None)
    assert httpx_mod is not None

    _reset_hf_sessions(monkeypatch)
    orig_get = hf_http.get_session
    assert transformers_hub.get_session is orig_get

    enable_hf_thread_local_sessions()
    wrapped_get = hf_http.get_session
    assert transformers_hub.get_session is wrapped_get
    enable_hf_thread_local_sessions()
    assert hf_http.get_session is wrapped_get  # idempotent

    b_in_flight = threading.Event()
    a_closed = threading.Event()

    class _FakeResp:
        status_code = 200
        headers: dict[str, str] = {}

    class _FakeClient:
        def __init__(self):
            self.closed = False

        def request(self, method, url, **kwargs):
            if self.closed:
                raise RuntimeError("Cannot send a request, as the client has been closed.")
            if url == "https://example.test/b":
                b_in_flight.set()
                assert a_closed.wait(timeout=5.0)
                assert not self.closed, "sibling thread's active client was closed!"
                return _FakeResp()
            if url == "https://example.test/a":
                raise httpx_mod.ConnectError("TLS EOF")
            return _FakeResp()

        def close(self):
            self.closed = True

    monkeypatch.setattr(hf_http, "_GLOBAL_CLIENT_FACTORY", _FakeClient)

    errors: list[BaseException] = []
    clients_seen: dict[str, list[_FakeClient]] = {}

    def run_b():
        try:
            clients_seen["b"] = [hf_http.get_session()]
            resp = hf_http.http_backoff("GET", "https://example.test/b", max_retries=1)
            assert resp.status_code == 200
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def run_a():
        try:
            assert b_in_flight.wait(timeout=5.0)
            first = hf_http.get_session()
            with pytest.raises(httpx_mod.ConnectError, match="TLS EOF"):
                hf_http.http_backoff("GET", "https://example.test/a", max_retries=0)
            second = hf_http.get_session()
            clients_seen["a"] = [first, second]
            a_closed.set()
        except BaseException as exc:  # pragma: no cover
            a_closed.set()
            errors.append(exc)

    tb = threading.Thread(target=run_b)
    ta = threading.Thread(target=run_a)
    tb.start()
    ta.start()
    tb.join(timeout=10.0)
    ta.join(timeout=10.0)
    assert not errors, errors

    b_client = clients_seen["b"][0]
    a_first, a_second = clients_seen["a"]
    assert b_client is not a_first
    assert not b_client.closed
    assert a_first.closed
    assert a_second is not a_first and not a_second.closed

    # set_client_factory() cleanly rotates the current thread's client.
    c1 = hf_http.get_session()
    hf_http.set_client_factory(lambda: _FakeClient())
    c2 = hf_http.get_session()
    assert c1.closed and c2 is not c1 and not c2.closed
    hf_http.close_session()
    assert c2.closed


def test_enable_hf_thread_local_sessions_fails_loudly_on_missing_internal(monkeypatch):
    import huggingface_hub.utils._http as hf_http

    _reset_hf_sessions(monkeypatch)
    monkeypatch.delattr(hf_http, "_GLOBAL_CLIENT_FACTORY")
    with pytest.raises(AttributeError):
        enable_hf_thread_local_sessions()
