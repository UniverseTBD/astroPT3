"""ADR 0014 §3 instrumentation: byte probe, step counters, loader wrapper.

Source attribution covers LegacySurvey and DESI, including duplicate fetches.
"""

import json
from pathlib import Path
from types import SimpleNamespace

from fsspec.caching import AllBytes
from fsspec.implementations.http import HTTPFile, HTTPFileSystem, HTTPStreamFile
from s3fs.core import S3File, S3FileSystem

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
    from huggingface_hub.hf_file_system import HfFileSystemFile, HfFileSystemStreamFile

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setattr(telemetry, "_probe_pid", None)
    monkeypatch.setattr(telemetry, "_REPO_TO_SOURCE", dict(telemetry._REPO_TO_SOURCE))
    monkeypatch.setattr(HfFileSystemFile, "_fetch_range", HfFileSystemFile._fetch_range)
    monkeypatch.setattr(HfFileSystemStreamFile, "read", HfFileSystemStreamFile.read)
    for cls, method in (
        (S3File, "_fetch_range"), (S3FileSystem, "_cat_file"), (HTTPFile, "_fetch_range"),
        (HTTPFile, "_fetch_all"), (HTTPStreamFile, "read"), (HTTPFileSystem, "_cat_file"),
    ):
        monkeypatch.setattr(cls, method, getattr(cls, method))
    # Isolate the cached filesystem instances whose bound methods the probe replaces.
    for cls in (S3FileSystem, HTTPFileSystem):
        monkeypatch.setattr(cls, "_cache", {})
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


def test_s3_and_http_probe_reports_cached_filesystem_reads(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import bench_report

    async def cat(self, path, start, end, **kwargs):
        return b"m" * (end - start)

    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))
    for cls in (S3FileSystem, HTTPFileSystem):
        monkeypatch.setattr(cls, "_cat_file", cat)
    for cls in (S3File, HTTPFile):
        monkeypatch.setattr(cls, "_fetch_range", lambda self, start, end: b"r" * (end - start))
    monkeypatch.setattr(HTTPStreamFile, "read", lambda self, num=-1: b"xy")

    bucket = "nasa-irsa-euclid-dr1"
    mirror = "https://archive.example.org/hats"
    telemetry.register_catalog_sources([
        {"name": "euclid_dr1", "repo": f"s3://{bucket}/hats", "mosaic": {"root": f"s3://{bucket}/dr1/MER"}},
        {"name": "mirror", "repo": mirror},
    ])
    # Install after both filesystems have cached their synchronous cat_file methods.
    s3, http = S3FileSystem(anon=True), HTTPFileSystem()
    assert telemetry.install_byte_probe(rank=0, worker=1)

    part = SimpleNamespace(path=f"{bucket}/hats/part.parquet")
    handle = SimpleNamespace(url=f"{mirror}/part.parquet", loc=10)
    assert len(S3File._fetch_range(part, 0, 128)) == 128
    assert len(s3.cat_file(f"{bucket}/dr1/MER/mosaic.fits", start=5760, end=6760)) == 1000
    assert len(HTTPFile._fetch_range(handle, 10, 50)) == 40
    assert HTTPStreamFile.read(handle, num=10) == b"xy"
    assert len(http.cat_file(f"{mirror}/mosaic.fits", start=10, end=210)) == 200

    records = [json.loads(line) for line in (tmp_path / "bytes.rank0.w1.jsonl").read_text().splitlines()]
    assert [(r["source"], r["start"], r["bytes"]) for r in records] == [
        ("euclid_dr1", 0, 128), ("euclid_dr1", 5760, 1000),
        ("mirror", 10, 40), ("mirror", 10, 2), ("mirror", 10, 200),
    ]
    wire = bench_report.summarise_bytes(tmp_path)
    assert wire["total_bytes"] == 128 + 1000 + 40 + 2 + 200
    for name, size, count in [("euclid_dr1", 1128, 2), ("mirror", 242, 3)]:
        assert wire["by_source"][name]["bytes"] == size
        assert wire["by_source"][name]["fetches"] == count


def test_byte_probe_strips_url_credentials_without_changing_request(tmp_path, monkeypatch):
    uri = "https://user:private@archive.example.org/hats/mosaic.fits?signature=private#private"

    async def cat(self, path, **kwargs):
        assert path == uri
        return b"abc"

    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(HTTPFileSystem, "_cat_file", cat)
    telemetry.register_catalog_sources([{"name": "mirror", "repo": uri}])
    assert telemetry.install_byte_probe()
    assert HTTPFileSystem().cat_file(uri) == b"abc"
    entry = json.loads((tmp_path / "bytes.rank0.main.jsonl").read_text())
    assert entry["source"] == "mirror"
    assert entry["path"] == "https://archive.example.org/hats/mosaic.fits"
    assert "private" not in str(telemetry._REPO_TO_SOURCE)


def test_http_byte_probe_records_whole_file_fetch_all_once(tmp_path, monkeypatch):
    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))

    def fake_fetch_all(self):
        if not isinstance(getattr(self, "cache", None), AllBytes):
            payload = b"f" * 1024
            self.cache = AllBytes(size=len(payload), fetcher=None, blocksize=None, data=payload)
            self.size = len(payload)

    monkeypatch.setattr(HTTPFile, "_fetch_all", fake_fetch_all)
    telemetry.register_catalog_sources([{"name": "mirror", "repo": "https://archive.example.org/hats"}])
    assert telemetry.install_byte_probe(rank=0, worker=None)

    handle = HTTPFile(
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
