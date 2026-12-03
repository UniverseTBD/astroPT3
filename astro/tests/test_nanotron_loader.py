"""CPU tests for the configured LSDB -> nanotron micro-batch adapter.

Only external LSDB/Dask I/O is faked; shared decoding and packing stay real.
"""

from contextlib import closing, nullcontext
from itertools import islice, repeat
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from legacy_fixture import TINY_CATALOG_STREAM, legacy_row, make_record, nested_frame

from astropt3.data import catalog_stream, nanotron_loader, telemetry
from astropt3.data.nanotron_loader import (
    PackedMicroBatches,
    build_astropt3_dataloader,
    consumer_seed,
    decode_legacy_image,
)
from astropt3.data.nanotron_loader import (
    regroup_micro_batch as regroup,
)
from astropt3.data.packing import ObjectSeq
from astropt3.tokenization import BOS_ID, PAD_ID, modality_token_ids

MBS = 2
SEQ_LEN = 896


def _frame(image_only=False):
    rows = []
    for i in range(6):
        record = make_record(i, image_only_fraction=0.0)
        rows.append({
            **legacy_row(i),
            "object_id_desi": f"desi-{i}",
            "spectrum_desi": record["spectrum"],
            "Z_desi": record["Z"],
            "ZWARN_BITS_desi": int(record["ZWARN"]),
        })
    frame = nested_frame(rows, ("image", "spectrum_desi"))
    if image_only:
        # Preserve the Arrow nested dtype for an entirely unmatched right side.
        for column in ("object_id_desi", "spectrum_desi", "Z_desi", "ZWARN_BITS_desi"):
            frame[column] = frame[column].mask(np.ones(len(frame), dtype=bool))
    return frame


@pytest.fixture(autouse=True)
def fake_lsdb(monkeypatch):
    state = SimpleNamespace(frames=lambda: repeat(_frame()), streams=[], sleeps=[])

    class FakeStream:
        npartitions = 3

        def __init__(self, anchor, *rights, min_catalogs=None, **kwargs):
            self.seed = kwargs["seed"]
            state.streams.append(self)

        def __iter__(self):
            return iter(state.frames())

    monkeypatch.setattr(catalog_stream, "open_catalog", lambda *a, **k: object())
    monkeypatch.setattr(catalog_stream, "LocalCluster", lambda **k: nullcontext())
    monkeypatch.setattr(catalog_stream, "Client", lambda *a: nullcontext())
    monkeypatch.setattr(catalog_stream, "CrossMatchStream", FakeStream)
    monkeypatch.setattr(catalog_stream.time, "sleep", state.sleeps.append)
    monkeypatch.delenv("ASTROPT3_TELEMETRY_DIR", raising=False)
    return state


def _stream(tiny_config, **kwargs):
    return PackedMicroBatches(
        tiny_config, MBS, SEQ_LEN, catalog_stream=TINY_CATALOG_STREAM, **kwargs
    )


def test_micro_batch_contract(tiny_config):
    registry = tiny_config.modality_registry()
    stream = _stream(tiny_config)
    assert isinstance(stream.catalog_stream, catalog_stream.CatalogStream)
    with closing(iter(stream)) as batches:
        for flat in islice(batches, 3):
            assert flat["input_ids"].shape == (MBS, SEQ_LEN)
            assert flat["position_ids"].shape == (MBS, SEQ_LEN)
            assert flat["input_ids"].dtype == torch.long
            for name in registry.names():
                mod = registry.get_config(name)
                mask = flat[f"{name}_mask"]
                values = flat[f"{name}_values"]
                positions = flat[f"{name}_positions"]
                assert mask.shape == (MBS, SEQ_LEN) and mask.dtype == torch.bool
                assert mask.any(), name
                assert values.shape == (int(mask.sum()), mod.input_size)
                assert values.dtype == torch.float32
                assert torch.isfinite(values).all()
                assert len(positions) == len(values)
                _, placeholder_id, _ = modality_token_ids(name)
                assert torch.equal(mask, flat["input_ids"] == placeholder_id)
                assert not mask[:, 0].any()
            assert (flat["position_ids"][:, 0] == 0).all()
            assert (flat["input_ids"][:, 0] == BOS_ID).all()


def test_batches_feed_hf_model(tiny_config, tiny_model):
    stream = _stream(tiny_config)
    names = tiny_config.modality_registry().names()
    with closing(iter(stream)) as batches, torch.no_grad():
        for flat in islice(batches, 3):
            out = tiny_model(**regroup(flat, names))
            assert torch.isfinite(out.loss)
            assert set(out.modality_losses) == set(names)


def test_image_only_records_ship_empty_spectra_tensors(tiny_config, tiny_model, fake_lsdb):
    fake_lsdb.frames = lambda: repeat(_frame(image_only=True))
    with closing(iter(_stream(tiny_config))) as batches:
        flat = next(batches)
    assert not flat["spectra_mask"].any()
    assert flat["spectra_values"].shape == (0, 64)
    assert flat["spectra_values"].dtype == torch.float32
    assert flat["spectra_positions"].shape == (0, 1)
    assert flat["Z_values"].shape == (0, 1)
    assert flat["Z_positions"].dtype == torch.long
    with torch.no_grad():
        out = tiny_model(**regroup(flat, tiny_config.modality_registry().names()))
    assert torch.isfinite(out.loss)
    assert set(out.modality_losses) == {"legacy_north_g", "legacy_north_r", "legacy_north_z", "ebv", "photometry"}


def test_open_draws_delegates_identity_and_epoch(tiny_config, fake_lsdb):
    stream = _stream(tiny_config, rank=2, seed=19)
    with closing(stream._open_draws(SimpleNamespace(id=3, num_workers=1))) as draws:
        for epoch in range(2):
            records = list(next(draws))
            assert len(records) == 6
            assert records[0]["object_id"] == "legacy:synth_00000000"
            assert stream._epoch == epoch
    assert len(fake_lsdb.streams) == 1
    assert fake_lsdb.streams[0].seed == consumer_seed(19, 2, 3, 0)


def test_open_draws_shards_by_rank_and_worker(tiny_config, monkeypatch):
    stream = _stream(tiny_config, rank=2, dp_size=3)
    shards = []
    monkeypatch.setattr(stream.catalog_stream, "draws", lambda **kw: shards.append(kw["shard"]) or iter(()))
    list(stream._open_draws(SimpleNamespace(id=1, num_workers=4)))
    assert shards == [(9, 12)]


@pytest.mark.parametrize("count", [3, 10_000])
def test_shard_sky_splits_whole_partitions(count):
    from lsdb import generate_catalog

    anchor = generate_catalog(500, 10, seed=1)
    footprint = catalog_stream._data_coverage(anchor)
    every = set(anchor.get_healpix_pixels())
    owned = [set(anchor.moc_search(catalog_stream._shard_sky(anchor, footprint, i, count)).get_healpix_pixels())
             for i in range(min(count, len(every)))]
    assert set().union(*owned) == every
    assert sum(map(len, owned)) == len(every)  # disjoint
    assert catalog_stream._shard_sky(anchor, footprint, len(every), count) == footprint.intersection(
        catalog_stream._shard_sky(anchor, footprint, 0, count))  # wraps past the partition count


def test_seeds_differ_across_rank_worker_and_retry():
    base = consumer_seed(42, 0, 0, 0)
    assert base != consumer_seed(42, 1, 0, 0)
    assert base != consumer_seed(42, 0, 1, 0)
    assert base != consumer_seed(42, 0, 0, 1)
    assert base == consumer_seed(42, 0, 0, 0)


def test_decoder_recovers_image():
    image = decode_legacy_image(legacy_row(3)["image"])
    assert set(image) == {"flux", "band"}
    assert image["flux"].shape == (3, 152, 152)
    assert image["flux"].dtype == np.float32
    assert image["band"] == ["des-g", "des-r", "des-z"]


def test_decoder_rejects_bad_shape():
    with pytest.raises(ValueError, match="flux has shape"):
        decode_legacy_image({"band": ["des-g"], "flux": [[0.0]]})


@pytest.mark.parametrize("dataframe", [False, True])
def test_spectrum_decoder_preserves_calibrated_payload(dataframe):
    spectrum = make_record(3, image_only_fraction=0.0)["spectrum"]
    payload = pd.DataFrame(spectrum) if dataframe else spectrum
    decoded = nanotron_loader._decode_spectrum(payload)
    assert set(decoded) == {"flux", "lambda", "mask"}
    for key, values in decoded.items():
        np.testing.assert_array_equal(values, spectrum[key])
        assert values.shape == (7781,)
        assert values.dtype == (bool if key == "mask" else np.float32)


class _AmbiguousBoolMapping:
    """A nested-pandas struct scalar must not be tested for truthiness."""

    def __init__(self, mapping):
        self._mapping = mapping

    def __bool__(self):
        raise ValueError("The truth value of a DataFrame is ambiguous.")

    def as_py(self):
        return self._mapping


def test_decoder_never_bool_checks_nested_image_scalar():
    image = decode_legacy_image(_AmbiguousBoolMapping(legacy_row(3)["image"]))
    assert image["flux"].shape == (3, 152, 152)


@pytest.mark.parametrize("error", [
    OSError("simulated storage blip"),
    TypeError("can't concat HfHubHTTPError to bytes"),
    TypeError("'HfHubHTTPError' object is not subscriptable"),
])
def test_transient_error_reopens_configured_stream(tiny_config, fake_lsdb, error):
    frame = _frame()

    def frames():
        yield frame
        if len(fake_lsdb.streams) == 1:
            raise error
        yield from repeat(frame)

    fake_lsdb.frames = frames
    with closing(iter(_stream(tiny_config))) as iterator:
        batches = list(islice(iterator, 3))
    assert len(fake_lsdb.streams) == 2
    assert fake_lsdb.streams[0].seed != fake_lsdb.streams[1].seed
    assert fake_lsdb.sleeps == [5]
    assert len(batches) == 3
    assert all(batch["input_ids"].shape == (MBS, SEQ_LEN) for batch in batches)


def test_swallowed_hub_error_signature_matches_real_fsspec_message():
    """Canary for exception objects swallowed into fsspec parquet block data."""
    import httpx
    from fsspec.caching import KnownPartsOfAFile
    from huggingface_hub.errors import HfHubHTTPError

    error = HfHubHTTPError(
        "transient 503",
        response=httpx.Response(
            503, request=httpx.Request("GET", "https://hf.co/f.parquet")
        ),
    )
    with pytest.raises(TypeError) as raised:
        KnownPartsOfAFile(
            blocksize=4,
            fetcher=lambda a, b: b"",
            size=8,
            data={(0, 4): b"PAR1", (4, 8): error},  # type: ignore[arg-type] -- regression: exception stored as block data
        )
    assert nanotron_loader._retryable(raised.value)
    assert nanotron_loader._retryable(
        TypeError("'HfHubHTTPError' object is not subscriptable")
    )
    assert not nanotron_loader._retryable(TypeError("ordinary"))
    assert not nanotron_loader._retryable(TypeError("'str' object is not subscriptable"))


def test_non_retryable_error_fails_immediately(tiny_config, fake_lsdb):
    def frames():
        yield _frame().iloc[:1]  # Not enough records to emit a batch before the error.
        raise ValueError("decode blew up")

    fake_lsdb.frames = frames
    with pytest.raises(ValueError, match="decode blew up"):
        next(iter(_stream(tiny_config)))
    assert len(fake_lsdb.streams) == 1
    assert not fake_lsdb.sleeps


def test_packing_keeps_each_record_once_and_preserves_base_shuffle(tiny_config):
    record = make_record(1, image_only_fraction=0.0)
    records = [{**record, "object_id": str(i)} for i in range(5)]
    sequencer = nanotron_loader.ObjectSequencer(tiny_config)
    objects = [sequencer.build(item, epoch=7) for item in records]
    stream = PackedMicroBatches(
        tiny_config, 2, len(objects[0]), catalog_stream=TINY_CATALOG_STREAM
    )
    stream._epoch = 7
    batches = list(stream._pack_records(iter(records)))
    assert len(batches) == 2
    for index, batch in enumerate(batches):
        expected = stream.collator.collate_rows(
            [[objects[2 * index]], [objects[2 * index + 1]]]
        )
        expected = nanotron_loader.flatten_packed_batch(expected, tiny_config, stream.seq_len)
        for key in batch:
            assert torch.equal(batch[key], expected[key])
    assert len({tuple(obj.input_ids.tolist()) for obj in objects}) > 1


def test_unequal_objects_use_best_fit_and_retire_rows_individually(tiny_config):
    config = type(tiny_config)(**{
        **tiny_config.to_dict(),
        "modalities": [m for m in tiny_config.modalities if m["name"] in {"legacy_north_g", "spectra"}],
    })
    full = make_record(1, image_only_fraction=0.0)
    kinds = ["image", "spectrum", "image", "both", "spectrum", "both",
             "image", "spectrum", "both", "image", "spectrum"]
    records = [
        {"object_id": str(i), **{key: full[key] for key in ("image", "spectrum")
                                if kind == "both" or key == kind}}
        for i, kind in enumerate(kinds)
    ]
    stream = PackedMicroBatches(config, 2, 542, catalog_stream=TINY_CATALOG_STREAM)
    objects = [stream.sequencer.build(record, epoch=7) for record in records]
    assert [len(obj) for obj in objects[:4]] == [147, 125, 147, 271]
    stream._epoch = 7
    # Best-fit across open rows (FIFO retirement on overflow) packs [3,4,7] to 521/542
    # instead of flushing both rows together when object 3 arrives.
    expected_full = [[[0, 1, 2], [3, 4, 7]]]
    batches = list(stream._pack_records(iter(records)))
    assert len(batches) == len(expected_full)
    for batch, rows in zip(batches, expected_full, strict=True):
        packed = stream.collator.collate_rows([[objects[i] for i in row] for row in rows])
        expected = nanotron_loader.flatten_packed_batch(packed, config, 542)
        for key in batch:
            assert torch.equal(batch[key], expected[key])

    # flush_tail drains every remaining open row in FIFO order without losing records.
    expected_all = [*expected_full, [[5, 6], [8, 9]], [[10], []]]
    flushed = list(stream._pack_records(iter(records), flush_tail=True))
    assert len(flushed) == len(expected_all)
    for batch, rows in zip(flushed, expected_all, strict=True):
        packed = stream.collator.collate_rows([[objects[i] for i in row] for row in rows])
        expected = nanotron_loader.flatten_packed_batch(packed, config, 542)
        for key in batch:
            assert torch.equal(batch[key], expected[key])


def test_best_fit_exact_fit_retires_without_evicting_open_rows(tiny_config):
    config = type(tiny_config)(**{
        **tiny_config.to_dict(),
        "modalities": [m for m in tiny_config.modalities if m["name"] in {"legacy_north_g", "spectra"}],
    })
    full = make_record(1, image_only_fraction=0.0)
    # Row 0 holds [0, 1] (294 tok); objects 2 and 3 (271 tok each) open row 1 and exact-fill
    # it to 542, retiring row 1 immediately while row 0 stays open to absorb object 4 (147 tok).
    kinds = ["image", "image", "both", "both", "image"]
    records = [
        {"object_id": str(i), **{key: full[key] for key in ("image", "spectrum")
                                if kind == "both" or key == kind}}
        for i, kind in enumerate(kinds)
    ]
    stream = PackedMicroBatches(config, 2, 542, catalog_stream=TINY_CATALOG_STREAM)
    objects = [stream.sequencer.build(record, epoch=0) for record in records]
    flushed = list(stream._pack_records(iter(records), flush_tail=True))
    assert len(flushed) == 1
    packed = stream.collator.collate_rows([[objects[2], objects[3]], [objects[0], objects[1], objects[4]]])
    expected = nanotron_loader.flatten_packed_batch(packed, config, 542)
    for key in flushed[0]:
        assert torch.equal(flushed[0][key], expected[key])


def test_best_fit_emits_old_rows_even_when_newer_rows_keep_filling(tiny_config, monkeypatch):
    stream = PackedMicroBatches(tiny_config, 2, 542, catalog_stream=TINY_CATALOG_STREAM)
    lengths = [147, 147] + [271] * 10

    def build(record, *, epoch=0):
        index = record["index"]
        ids = torch.full((lengths[index],), 1000 + index, dtype=torch.long)
        ids[0] = BOS_ID
        return ObjectSeq(input_ids=ids, masks={}, values={}, positions={}, object_id=str(index))

    monkeypatch.setattr(stream.sequencer, "build", build)
    monkeypatch.setattr(stream, "_open_records", lambda worker: ({"index": i} for i in range(len(lengths))))
    batches = [batch["input_ids"][batch["position_ids"] == 1].tolist() for batch in stream]
    # The 271-token objects never fit the first row but fill newer rows in pairs.
    assert {1000, 1001} <= set(batches[0] + batches[1])
    assert sorted(obj for batch in batches for obj in batch) == list(range(1000, 1000 + len(lengths)))


def test_best_fit_prefers_fuller_newer_row_and_breaks_ties_oldest_first(tiny_config, monkeypatch):
    def pack(lengths):
        stream = PackedMicroBatches(tiny_config, 2, 500, catalog_stream=TINY_CATALOG_STREAM)
        objects = [
            ObjectSeq(
                input_ids=torch.tensor([BOS_ID, *([2 + i] * (length - 1))], dtype=torch.long),
                masks={}, values={}, positions={}, object_id=f"obj-{i}",
            )
            for i, length in enumerate(lengths)
        ]
        monkeypatch.setattr(stream.sequencer, "build", lambda record, *, epoch=0: objects[record["i"]])
        batches = list(stream._pack_records(({"i": i} for i in range(len(lengths))), flush_tail=True))
        return stream, objects, batches

    # 100 fits both row 0 (200) and row 1 (350); best-fit picks row 1 so 300 exact-fills row 0.
    stream, objs, batches = pack([200, 350, 100, 300])
    assert len(batches) == 1
    expected = nanotron_loader.flatten_packed_batch(
        stream.collator.collate_rows([[objs[0], objs[3]], [objs[1], objs[2]]]), tiny_config, 500
    )
    assert torch.equal(batches[0]["input_ids"], expected["input_ids"])

    # Equal-fill tie (both at 300) goes to the oldest open row (row 0).
    stream, objs, batches = pack([300, 300, 100])
    assert len(batches) == 1
    expected = nanotron_loader.flatten_packed_batch(
        stream.collator.collate_rows([[objs[0], objs[2]], [objs[1]]]), tiny_config, 500
    )
    assert torch.equal(batches[0]["input_ids"], expected["input_ids"])


def test_best_fit_packing_utilization_and_anchor_accounting(tiny_config, monkeypatch, tmp_path):
    import random

    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))
    rng = random.Random(115)
    # Realistic AstroPT3 multi-survey whole-object lengths (450..1800 tok at seq_len=4096, mbs=32).
    palette = [450, 595, 595, 595, 595, 725, 725, 1180, 1360, 1750]
    records = [
        {
            "object_id": f"obj-{i}",
            "length": rng.choice(palette) + rng.randint(-10, 10),
            "anchor_path": "north" if i % 5 == 0 else "south",
        }
        for i in range(2500)
    ]
    stream = PackedMicroBatches(tiny_config, 32, 4096, catalog_stream=TINY_CATALOG_STREAM)

    def fake_build(record, *, epoch=0):
        ids = torch.full((record["length"],), 2, dtype=torch.long)
        ids[0] = BOS_ID
        return ObjectSeq(input_ids=ids, masks={}, values={}, positions={}, object_id=record["object_id"])

    monkeypatch.setattr(stream.sequencer, "build", fake_build)
    batches = list(stream._pack_records(iter(records), flush_tail=True))
    full_batches = batches[:-1]
    assert len(full_batches) >= 15

    utils = [int((b["input_ids"] != PAD_ID).sum()) / (32 * 4096) for b in full_batches]
    assert sum(utils) / len(utils) >= 0.93
    assert sorted(utils)[len(utils) // 10] >= 0.90

    # Every input record appears once with exact per-batch anchor telemetry and intact object boundaries.
    totals = {"north": [0, 0], "south": [0, 0]}
    for batch in batches:
        ids, pos = batch["input_ids"], batch["position_ids"]
        nonpad = int((ids != PAD_ID).sum())
        n_objects = int((ids == BOS_ID).sum())
        assert ((ids == BOS_ID) == ((pos == 0) & (ids != PAD_ID))).all()
        anchors = batch[telemetry.ANCHOR_METADATA]
        assert sum(c["objects"] for c in anchors.values()) == n_objects
        assert sum(c["tokens_nonpad"] for c in anchors.values()) == nonpad
        for name, counts in anchors.items():
            totals[name][0] += counts["objects"]
            totals[name][1] += counts["tokens_nonpad"]

    for name in ("north", "south"):
        expected_objs = [r for r in records if r["anchor_path"] == name]
        assert totals[name] == [len(expected_objs), sum(r["length"] for r in expected_objs)]


def test_catalog_stream_argument_is_required(tiny_config):
    with pytest.raises(TypeError, match="catalog_stream"):
        PackedMicroBatches(tiny_config, MBS, SEQ_LEN)  # pyright: ignore[reportCallIssue] -- deliberately missing required spec


@pytest.mark.parametrize("spec", [None, {}, {"catalogs": []}, {"catalogs": "legacy"}])
def test_missing_or_invalid_catalogs_are_rejected(tiny_config, spec):
    with pytest.raises(ValueError, match="catalog_stream"):
        PackedMicroBatches(tiny_config, MBS, SEQ_LEN, catalog_stream=spec)


def test_builder_rejects_missing_catalogs_and_old_selection(tiny_config):
    for args in (SimpleNamespace(), SimpleNamespace(crossmatch_desi=True)):
        with pytest.raises(ValueError, match="catalog_stream"):
            build_astropt3_dataloader(args, tiny_config, MBS, SEQ_LEN, 0, 1)


@pytest.mark.parametrize("obsolete", [
    {"ar_replicas": 2}, {"replica_placement": 2},
    {"crossmatch_desi": False}, {"crossmatch_desi": True},
])
def test_removed_selection_and_replica_options_are_rejected(tiny_config, obsolete):
    with pytest.raises(TypeError, match=next(iter(obsolete))):
        PackedMicroBatches(
            tiny_config, MBS, SEQ_LEN, catalog_stream=TINY_CATALOG_STREAM, **obsolete
        )  # pyright: ignore[reportArgumentType] -- deliberately invalid kwargs
