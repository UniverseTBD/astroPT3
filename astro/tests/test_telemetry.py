"""ADR 0014 §3 instrumentation: byte probe, step counters, loader wrapper.

Source attribution covers LegacySurvey and DESI, including duplicate fetches.
"""

import json

import pytest
import torch
from legacy_fixture import TINY_CATALOG_STREAM

from astropt3.data import telemetry
from astropt3.data.nanotron_loader import PackedMicroBatches
from astropt3.tokenization import BOS_ID, PAD_ID, modality_token_ids

MBS, SEQ_LEN = 2, 512
NORTH_G_ID = modality_token_ids("legacy_north_g")[1]


@pytest.fixture(autouse=True)
def _reset_counters(monkeypatch):
    import fsspec.implementations.http as http_fs
    import s3fs.core as s3fs_core
    from huggingface_hub.hf_file_system import HfFileSystemFile, HfFileSystemStreamFile

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setattr(telemetry, "_probe_pid", None)
    monkeypatch.setattr(telemetry, "_REPO_TO_SOURCE", dict(telemetry._REPO_TO_SOURCE))
    monkeypatch.setattr(HfFileSystemFile, "_fetch_range", HfFileSystemFile._fetch_range)
    monkeypatch.setattr(HfFileSystemStreamFile, "read", HfFileSystemStreamFile.read)
    monkeypatch.setattr(s3fs_core.S3File, "_fetch_range", s3fs_core.S3File._fetch_range)
    monkeypatch.setattr(s3fs_core.S3FileSystem, "_cat_file", s3fs_core.S3FileSystem._cat_file)
    monkeypatch.setattr(http_fs.HTTPFile, "_fetch_range", http_fs.HTTPFile._fetch_range)
    monkeypatch.setattr(http_fs.HTTPFile, "_fetch_all", http_fs.HTTPFile._fetch_all)
    monkeypatch.setattr(http_fs.HTTPStreamFile, "read", http_fs.HTTPStreamFile.read)
    monkeypatch.setattr(http_fs.HTTPFileSystem, "_cat_file", http_fs.HTTPFileSystem._cat_file)
    telemetry.drain_step()
    yield
    telemetry.drain_step()


def test_telemetry_is_off_without_the_env_var(monkeypatch):
    monkeypatch.delenv(telemetry.TELEMETRY_DIR_ENV, raising=False)
    assert telemetry.telemetry_dir() is None
    loader = object()
    assert telemetry.instrument(loader) is loader  # untouched, zero cost


def test_source_attribution_covers_the_legacy_anchor():
    anchor = "hf://datasets/hugging-science/MMU_LegacySurvey_North_DR11/x.parquet"
    assert telemetry.source_of_path(anchor) == "legacy"
    assert telemetry.source_of_path("datasets/hugging-science/mmu_desi_DR1/y.parquet") == "desi"
    assert telemetry.source_of_path("s3://somewhere/else.parquet") == "unknown"


def test_step_counters_match_a_hand_computed_micro_batch():
    input_ids = torch.tensor([[BOS_ID, NORTH_G_ID, NORTH_G_ID, PAD_ID], [BOS_ID, NORTH_G_ID, PAD_ID, PAD_ID]])
    flat = {
        "input_ids": input_ids,
        "legacy_north_g_mask": input_ids == NORTH_G_ID,
        "legacy_north_g_values": torch.zeros((3, 64)),
        "spectra_mask": torch.zeros((2, 4), dtype=torch.bool),
        "spectra_values": torch.empty((0, 256)),
    }
    telemetry.observe_micro_batch(flat, wait_s=0.25)
    record = telemetry.drain_step()

    assert record["micro_batches"] == 1
    assert record["loader_wait_s"] == pytest.approx(0.25)
    assert record["tokens_total"] == 8
    assert record["tokens_nonpad"] == 5  # three pads
    assert record["utilisation_packing"] == pytest.approx(5 / 8)
    assert record["loss_tokens"] == {"legacy_north_g": 3}  # absent modality contributes nothing
    assert record["target_values"] == {"legacy_north_g": 3 * 64}
    assert record["rows"] == 2  # one <|bos|> per packed row here
    assert record["rows_per_s"] == pytest.approx(2 / 0.25)

    # draining resets, so the next step starts clean
    drained = telemetry.drain_step()
    assert drained["tokens_total"] == 0
    assert drained["rows"] == 0
    assert drained["rows_per_s"] == 0.0


def test_counters_accumulate_across_the_micro_batches_of_one_step():
    flat = {
        "input_ids": torch.tensor([[BOS_ID, NORTH_G_ID, PAD_ID, PAD_ID]]),
        "legacy_north_g_mask": torch.tensor([[False, True, False, False]]),
        "legacy_north_g_values": torch.zeros((1, 64)),
    }
    telemetry.observe_micro_batch(flat, wait_s=0.1)
    telemetry.observe_micro_batch(flat, wait_s=0.4)
    record = telemetry.drain_step()
    assert record["micro_batches"] == 2
    assert record["loader_wait_s"] == pytest.approx(0.5)
    assert record["tokens_nonpad"] == 4
    assert record["loss_tokens"] == {"legacy_north_g": 2}
    assert record["rows"] == 2  # one row per micro-batch, accumulated
    assert record["rows_per_s"] == pytest.approx(2 / 0.5)


def test_rows_counts_galaxies_not_tensor_rows():
    """A packed row can hold several objects — ``rows`` must count objects."""
    input_ids = torch.tensor([[BOS_ID, NORTH_G_ID, BOS_ID, NORTH_G_ID, PAD_ID]])
    flat = {"input_ids": input_ids}
    telemetry.observe_micro_batch(flat, wait_s=1.0)
    record = telemetry.drain_step()
    assert record["rows"] == 2  # two packed objects in one tensor row
    assert record["rows_per_s"] == pytest.approx(2.0)


def test_loader_wrapper_times_batches_and_proxies(tiny_config, tmp_path, monkeypatch):
    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))
    # ADR 0015: no dataset checkpoint state to reach through the wrapper —
    # only the plain DataLoader surface (dataset, num_workers, iteration).
    dataset = PackedMicroBatches(tiny_config, MBS, SEQ_LEN, catalog_stream=TINY_CATALOG_STREAM)
    loader = torch.utils.data.DataLoader(dataset, batch_size=None)
    wrapped = telemetry.instrument(loader)
    assert isinstance(wrapped, telemetry.TelemetryLoader)
    assert wrapped.dataset is dataset
    assert wrapped.num_workers == 0


def test_write_step_appends_one_line_per_step(tmp_path, monkeypatch):
    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))
    telemetry.write_step(1, {"tokens_nonpad": 7}, rank=1)
    telemetry.write_step(2, {"tokens_nonpad": 9}, rank=1)
    lines = (tmp_path / "steps.rank1.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in lines] == [1, 2]
    assert json.loads(lines[1])["tokens_nonpad"] == 9


def test_byte_probe_records_payload_bytes(tmp_path, monkeypatch):
    """The probe must count RETURNED payload, not requests (§11)."""
    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))
    monkeypatch.setenv("RANK", "7")

    from huggingface_hub.hf_file_system import HfFileSystemFile

    monkeypatch.setattr(
        HfFileSystemFile,
        "_fetch_range",
        lambda self, start, end: b"x" * (end - start),
        raising=False,
    )
    assert telemetry.install_byte_probe(rank=0, worker=3)

    fake = HfFileSystemFile.__new__(HfFileSystemFile)
    object.__setattr__(
        fake,
        "path",
        "datasets/hugging-science/MMU_LegacySurvey_North_DR11/part.parquet",
    )
    payload = HfFileSystemFile._fetch_range(fake, 100, 356)
    assert len(payload) == 256

    entry = json.loads((tmp_path / "bytes.rank7.w3.jsonl").read_text().splitlines()[0])
    assert entry["rank"] == 7
    assert entry["dp_rank"] == 0
    assert entry["bytes"] == 256
    assert (entry["start"], entry["end"]) == (100, 356)
    assert entry["source"] == "legacy"
    assert entry["worker"] == 3
    assert entry["wait_s"] >= 0
    # The same range fetched twice costs bytes twice; never deduplicate it.
    HfFileSystemFile._fetch_range(fake, 100, 356)
    records = [json.loads(line) for line in (tmp_path / "bytes.rank7.w3.jsonl").read_text().splitlines()]
    assert sum(record["bytes"] for record in records) == 512


def test_stream_probe_counts_returned_payload_not_requested_length(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from huggingface_hub.hf_file_system import HfFileSystemStreamFile

    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(HfFileSystemStreamFile, "read", lambda self, length=-1: b"abc")
    assert telemetry.install_byte_probe(rank=0)
    assert telemetry.install_byte_probe(rank=0)  # idempotent, no doubled log
    fake = SimpleNamespace(loc=12, path="datasets/hugging-science/mmu_desi_DR1/properties")
    assert HfFileSystemStreamFile.read(fake, 999) == b"abc"  # pyright: ignore[reportArgumentType] -- fake remote file
    records = (tmp_path / "bytes.rank0.main.jsonl").read_text().splitlines()
    assert len(records) == 1
    entry = json.loads(records[0])
    assert entry["bytes"] == 3
    assert entry["source"] == "desi"
    assert entry["worker"] is None


def test_s3_and_http_byte_probes_record_wire_bytes_for_bench_report(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    import fsspec.implementations.http as http_fs
    import s3fs.core as s3fs_core

    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(s3fs_core.S3File, "_fetch_range", lambda self, start, end: b"s" * (end - start))

    async def fake_s3_cat(self, path, version_id=None, start=None, end=None, **kwargs):
        return b"m" * ((end - start) if start is not None and end is not None else 64)

    async def fake_http_cat(self, url, start=None, end=None, **kwargs):
        return b"h" * ((end - start) if start is not None and end is not None else 32)

    monkeypatch.setattr(s3fs_core.S3FileSystem, "_cat_file", fake_s3_cat)
    monkeypatch.setattr(http_fs.HTTPFile, "_fetch_range", lambda self, start, end: b"r" * (end - start))
    monkeypatch.setattr(http_fs.HTTPStreamFile, "read", lambda self, num=-1: b"xy")
    monkeypatch.setattr(http_fs.HTTPFileSystem, "_cat_file", fake_http_cat)
    telemetry.register_catalog_sources([
        {"name": "euclid_dr1", "repo": "s3://nasa-irsa-euclid-dr1/contributed/dr1/hats/reformatted_catalogs/mer_catalogue_wide_survey",
         "mosaic": {"root": "s3://nasa-irsa-euclid-dr1/dr1/MER"}},
        {"name": "mirror", "repo": "https://archive.example.org/hats"},
    ])
    assert telemetry.install_byte_probe(rank=0, worker=1)

    s3_file = SimpleNamespace(path="nasa-irsa-euclid-dr1/contributed/dr1/hats/reformatted_catalogs/mer_catalogue_wide_survey/part.parquet")
    assert len(s3fs_core.S3File._fetch_range(s3_file, 0, 128)) == 128
    assert len(asyncio.run(s3fs_core.S3FileSystem._cat_file(
        object(), "nasa-irsa-euclid-dr1/dr1/MER/102152912/VIS/mosaic.fits", start=5760, end=6760
    ))) == 1000
    http_file = SimpleNamespace(url="https://archive.example.org/hats/Npix=0.parquet")
    assert len(http_fs.HTTPFile._fetch_range(http_file, 10, 50)) == 40
    assert http_fs.HTTPStreamFile.read(SimpleNamespace(url="https://archive.example.org/hats/hats.properties", loc=0), num=10) == b"xy"
    assert len(asyncio.run(http_fs.HTTPFileSystem._cat_file(
        object(), "https://archive.example.org/hats/mosaic.fits", start=0, end=200
    ))) == 200

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import bench_report

    wire = bench_report.summarise_bytes(tmp_path)
    assert wire["total_bytes"] == 128 + 1000 + 40 + 2 + 200
    assert wire["by_source"]["euclid_dr1"]["bytes"] == 1128
    assert wire["by_source"]["euclid_dr1"]["fetches"] == 2
    assert wire["by_source"]["mirror"]["bytes"] == 242
    assert wire["by_source"]["mirror"]["fetches"] == 3


def test_byte_probe_rebinds_already_cached_s3_and_http_filesystems(tmp_path, monkeypatch):
    import fsspec
    import fsspec.implementations.http as http_fs
    import s3fs.core as s3fs_core

    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))

    async def fake_s3_cat(self, path, version_id=None, start=None, end=None, **kwargs):
        return b"s" * (end - start)

    async def fake_http_cat(self, url, start=None, end=None, **kwargs):
        return b"h" * (end - start)

    monkeypatch.setattr(s3fs_core.S3FileSystem, "_cat_file", fake_s3_cat)
    monkeypatch.setattr(http_fs.HTTPFileSystem, "_cat_file", fake_http_cat)

    # Instantiate and cache BOTH filesystems BEFORE install_byte_probe runs.
    s3_inst = s3fs_core.S3FileSystem(anon=True)
    http_inst = fsspec.filesystem("http")
    try:
        telemetry.register_catalog_sources([
            {"name": "euclid_cached", "repo": "s3://nasa-irsa-euclid-dr1/dr1/MER"},
            {"name": "http_cached", "repo": "https://archive.example.org/tiles"},
        ])
        assert telemetry.install_byte_probe(rank=0, worker=None)

        # Calling .cat_file on the pre-existing cached instances must still log wire bytes!
        assert len(s3_inst.cat_file("nasa-irsa-euclid-dr1/dr1/MER/tile.fits", start=0, end=512)) == 512
        assert len(http_inst.cat_file("https://archive.example.org/tiles/tile.fits", start=10, end=110)) == 100

        records = [json.loads(line) for line in (tmp_path / "bytes.rank0.main.jsonl").read_text().splitlines()]
        assert [(r["source"], r["start"], r["bytes"]) for r in records] == [
            ("euclid_cached", 0, 512),
            ("http_cached", 10, 100),
        ]
    finally:
        s3fs_core.S3FileSystem.clear_instance_cache()
        http_fs.HTTPFileSystem.clear_instance_cache()


def test_http_byte_probe_records_whole_file_fetch_all_once(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import fsspec.implementations.http as http_fs
    from fsspec.caching import AllBytes

    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))

    def fake_fetch_all(self):
        if not isinstance(getattr(self, "cache", None), AllBytes):
            payload = b"f" * 1024
            self.cache = AllBytes(size=len(payload), fetcher=None, blocksize=None, data=payload)
            self.size = len(payload)

    monkeypatch.setattr(http_fs.HTTPFile, "_fetch_all", fake_fetch_all)
    telemetry.register_catalog_sources([{"name": "mirror", "repo": "https://archive.example.org/hats"}])
    assert telemetry.install_byte_probe(rank=0, worker=None)

    handle = http_fs.HTTPFile(
        fs=SimpleNamespace(),
        url="https://archive.example.org/hats/point_map.fits",
        size=1024,
        block_size=512,
    )
    assert len(handle.read()) == 1024
    # Calling _fetch_all again once AllBytes is already populated must not double-log.
    handle._fetch_all()
    records = [json.loads(line) for line in (tmp_path / "bytes.rank0.main.jsonl").read_text().splitlines()]
    assert [(r["source"], r["start"], r["bytes"]) for r in records] == [("mirror", 0, 1024)]
