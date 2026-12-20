"""Offline draw-local echoes: packing, scheduling, and worker/main accounting."""

import random
import threading
from collections import Counter
from contextlib import closing
from itertools import repeat
from types import SimpleNamespace

import pytest
import torch
from legacy_fixture import TINY_CATALOG_STREAM, make_record

from astropt3.data import catalog_stream, nanotron_loader, telemetry
from astropt3.data.echo import ECHO_METADATA, echo_draw
from astropt3.data.nanotron_loader import (
    PackedMicroBatches,
    build_astropt3_dataloader,
    consumer_seed,
    flatten_packed_batch,
)
from astropt3.data.packing import ObjectSequencer, PackedCollator
from astropt3.tokenization import BOS_ID, PAD_ID


class FiniteDraws(PackedMicroBatches):
    def __init__(self, *args, draws, **kwargs):
        super().__init__(*args, **kwargs)
        self.draws = draws
        self.fetched = []

    def _open_draws(self, worker, *, stop=None):  # pyright: ignore[reportIncompatibleMethodOverride] -- deliberately finite test source
        for epoch, records in enumerate(self.draws):
            self.fetched.append(epoch)
            yield epoch, iter(records)


def _no_io(*args, **kwargs):
    pytest.fail("an offline draw test tried to open live data")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv(telemetry.TELEMETRY_DIR_ENV, raising=False)
    monkeypatch.setattr(catalog_stream, "open_catalog", _no_io)
    monkeypatch.setattr(catalog_stream, "LocalCluster", _no_io)
    monkeypatch.setattr(nanotron_loader, "install_byte_probe", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    telemetry.drain_step()
    yield
    telemetry.drain_step()


@pytest.fixture
def tiny_config(tiny_config):
    # Echo tests need one span per payload to keep the expected packing fixed.
    return type(tiny_config)(**{
        **tiny_config.to_dict(),
        "modalities": [m for m in tiny_config.modalities if m["name"] in {"legacy_north_g", "spectra"}],
    })


@pytest.fixture
def records():
    return [
        {key: record[key] for key in ("object_id", "image", "spectrum")}
        for record in (make_record(i, image_only_fraction=0.0) for i in range(10))
    ]


def _only(record, modality):
    return {"object_id": record["object_id"], modality: record[modality]}


def _pack(config, rows, seq_len, epoch=0):
    sequencer = ObjectSequencer(config)
    objects = [[sequencer.build(record, epoch=epoch) for record in row] for row in rows]
    return flatten_packed_batch(
        PackedCollator(config, seq_len).collate_rows(objects), config, seq_len
    )


def _payload_key(batch):
    return tuple(
        (key, value.numpy().tobytes())
        for key, value in sorted(batch.items())
        if key.endswith("_values")
    )


def _assert_tensors_equal(actual, expected):
    assert set(actual) - {ECHO_METADATA} == set(expected) - {ECHO_METADATA}
    for key in expected:
        if key != ECHO_METADATA:
            assert torch.equal(actual[key], expected[key]), key


def test_draw_schedule_counts_first_exposures_and_keeps_payloads(tiny_config, records):
    bases = [
        _pack(tiny_config, [[_only(records[0], "image")]], 300),
        _pack(tiny_config, [[_only(records[1], "spectrum")]], 300),
        _pack(tiny_config, [[records[2]]], 300),
    ]
    snapshots = [{key: value.clone() for key, value in batch.items()} for batch in bases]
    python_rng, torch_rng = random.getstate(), torch.random.get_rng_state()
    emitted = list(echo_draw(bases, tiny_config, echo_factor=3, seed=0))
    assert random.getstate() == python_rng
    assert torch.equal(torch.random.get_rng_state(), torch_rng)

    keys = [_payload_key(batch) for batch in bases]
    order = [keys.index(_payload_key(batch)) for batch in emitted]
    expected_order = list(range(3)) * 3
    random.Random(0).shuffle(expected_order)
    assert order == expected_order
    assert Counter(order) == {0: 3, 1: 3, 2: 3}
    assert order != [index for index in dict.fromkeys(order) for _ in range(3)]

    uses = Counter()
    changed = False
    for batch, batch_index in zip(emitted, order, strict=True):
        base = snapshots[batch_index]
        assert batch[ECHO_METADATA] == (uses[batch_index], 3)
        if uses[batch_index] == 0 or batch_index < 2:
            _assert_tensors_equal(batch, base)
        else:
            changed |= not torch.equal(batch["input_ids"], base["input_ids"])
        uses[batch_index] += 1
        for key in base:
            if key == "position_ids" or key.endswith(("_values", "_positions")):
                assert torch.equal(batch[key], base[key]), key
        for name in tiny_config.modality_registry().names():
            placeholder = tiny_config.modality_registry().get_config(name).token_ids[1]
            assert torch.equal(batch[f"{name}_mask"], batch["input_ids"] == placeholder)
    assert changed, "the chosen multimodal replays should redraw span order"
    for base, snapshot in zip(bases, snapshots, strict=True):
        assert ECHO_METADATA not in base
        _assert_tensors_equal(base, snapshot)

    repeated = list(echo_draw(bases, tiny_config, echo_factor=3, seed=0))
    for batch, replay in zip(emitted, repeated, strict=True):
        assert batch[ECHO_METADATA] == replay[ECHO_METADATA]
        _assert_tensors_equal(batch, replay)
    different = list(echo_draw(bases, tiny_config, echo_factor=3, seed=43))
    assert [_payload_key(batch) for batch in different] != [_payload_key(batch) for batch in emitted]


@pytest.mark.parametrize("modality,seq_len", [("image", 200), ("spectrum", 160), (None, 300)])
def test_draws_never_mix_prefetch_at_most_one_ahead_and_keep_tail(
    tiny_config, records, modality, seq_len, monkeypatch
):
    if modality:
        records = [_only(record, modality) for record in records]
    draws = [records[:3], records[3:6], records[6:9]]
    dataset = FiniteDraws(
        tiny_config, 2, seq_len, catalog_stream=TINY_CATALOG_STREAM,
        draws=draws, echo_factor=3, seed=19, rank=2,
    )
    worker = SimpleNamespace(id=3)
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: worker)
    iterator = iter(dataset)
    for epoch, draw in enumerate(draws):
        bases = [
            _pack(tiny_config, [[draw[i]], [draw[i + 1]] if i + 1 < len(draw) else []], seq_len, epoch)
            for i in range(0, len(draw), 2)
        ]
        expected = list(echo_draw(
            bases, tiny_config, echo_factor=3, seed=consumer_seed(19, 2, 3, epoch)
        ))
        actual = []
        for reference in expected:
            batch = next(iterator)
            # Bounded depth-1 lookahead: draw epoch+1 may pack during epoch, never epoch+2.
            assert dataset.fetched[: epoch + 1] == list(range(epoch + 1))
            assert len(dataset.fetched) <= min(len(draws), epoch + 2), "prefetched more than one draw ahead"
            assert batch[ECHO_METADATA] == reference[ECHO_METADATA]
            _assert_tensors_equal(batch, reference)
            actual.append(batch)
        assert Counter(_payload_key(batch) for batch in actual) == {
            _payload_key(base): 3 for base in bases
        }
        assert sum(int((batch["input_ids"] == BOS_ID).sum()) for batch in actual) == 9
    with pytest.raises(StopIteration):
        next(iterator)


def test_draw_lookahead_overlaps_next_draw_and_bounds_depth(tiny_config, records, monkeypatch):
    """Next draw begins preparing during draw 0 echoes, but draw 2 blocks until draw 0 finishes."""
    draw1_started = threading.Event()
    release_draw1 = threading.Event()
    draw1_consumed = threading.Event()
    draw2_started = threading.Event()
    closed = threading.Event()

    class GatedDraws(PackedMicroBatches):
        def _open_draws(self, worker, *, stop=None):  # pyright: ignore[reportIncompatibleMethodOverride]
            def draw1_records():
                yield records[1]
                draw1_consumed.set()

            try:
                yield 0, iter([records[0]])
                draw1_started.set()
                assert release_draw1.wait(timeout=5.0), "draw 1 was never released"
                yield 1, draw1_records()
                draw2_started.set()
                yield 2, iter([records[2]])
            finally:
                closed.set()

    dataset = GatedDraws(
        tiny_config, 1, 300, catalog_stream=TINY_CATALOG_STREAM, echo_factor=3, seed=7
    )
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=0))
    with closing(iter(dataset)) as iterator:
        first = next(iterator)
        assert first[ECHO_METADATA] == (0, 3)
        # Draw 1 starts preparing in the background while draw 0 is still echoing.
        assert draw1_started.wait(timeout=2.0), "draw 1 did not start prefetching during draw 0"
        release_draw1.set()
        assert draw1_consumed.wait(timeout=2.0), "draw 1 did not finish packing during draw 0"
        # Even after draw 1 finishes packing, draw 2 must NOT be pulled until draw 0 finishes.
        assert not draw2_started.wait(timeout=0.15), "prefetched draw 2 while draw 0 was still active"
        assert next(iterator)[ECHO_METADATA] == (1, 3)
        assert next(iterator)[ECHO_METADATA] == (2, 3)
        # Transitioning to draw 1 immediately serves the already-packed draw 1 and unblocks draw 2.
        draw1_first = next(iterator)
        assert draw1_first[ECHO_METADATA] == (0, 3)
        assert draw2_started.wait(timeout=2.0), "draw 2 did not start after draw 0 completed"
    assert closed.is_set(), "closing iterator early must close the upstream draw generator"


def test_draw_lookahead_aborts_packing_on_early_close(tiny_config, records, monkeypatch):
    """Closing the iterator while draw 1 is packing stops without finishing the draw."""
    draw1_packing = threading.Event()
    closed = threading.Event()

    class InfiniteSecondDraw(PackedMicroBatches):
        def _open_draws(self, worker, *, stop=None):  # pyright: ignore[reportIncompatibleMethodOverride]
            def infinite_records():
                for i, record in enumerate(repeat(records[1])):
                    if i == 2:
                        draw1_packing.set()
                    yield record

            try:
                yield 0, iter([records[0]])
                yield 1, infinite_records()
            finally:
                closed.set()

    dataset = InfiniteSecondDraw(
        tiny_config, 1, 300, catalog_stream=TINY_CATALOG_STREAM, echo_factor=2, seed=7
    )
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=0))
    with closing(iter(dataset)) as iterator:
        assert next(iterator)[ECHO_METADATA] == (0, 2)
        assert draw1_packing.wait(timeout=2.0), "draw 1 did not start packing during draw 0"
    assert closed.is_set(), "early close must abort mid-pack and close the upstream draw generator"


def test_draw_lookahead_defers_errors_until_draw_boundary(tiny_config, records, monkeypatch):
    """A failure while prefetching draw 1 must not corrupt draw 0 and must surface at draw 1."""
    draw1_failed = threading.Event()
    closed = threading.Event()

    class FailingSecondDraw(PackedMicroBatches):
        def _open_draws(self, worker, *, stop=None):  # pyright: ignore[reportIncompatibleMethodOverride]
            try:
                yield 0, iter([records[0]])
                draw1_failed.set()
                raise ValueError("bad draw 1")
            finally:
                closed.set()

    dataset = FailingSecondDraw(
        tiny_config, 1, 300, catalog_stream=TINY_CATALOG_STREAM, echo_factor=2, seed=5
    )
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=0))
    with closing(iter(dataset)) as iterator:
        assert next(iterator)[ECHO_METADATA] == (0, 2)
        assert next(iterator)[ECHO_METADATA] == (1, 2)
        with pytest.raises(ValueError, match="bad draw 1"):
            next(iterator)
    assert closed.is_set()

    # Closing after draw 0's first exposure suppresses the prefetched draw-1 error cleanly.
    draw1_failed.clear()
    closed.clear()
    with closing(iter(dataset)) as iterator:
        assert next(iterator)[ECHO_METADATA] == (0, 2)
        assert draw1_failed.wait(timeout=2.0)
    assert closed.is_set()


def test_draw_lookahead_runs_real_local_cluster_on_background_thread(monkeypatch):
    """Real in-process Dask LocalCluster + Client work and tear down on the prefetch thread."""
    import pandas as pd
    from dask.distributed import LocalCluster
    from lsdb.loaders.dataframe.from_dataframe import from_dataframe

    from astropt3.configuration_astropt3 import DEFAULT_MODALITIES, AstroPT3Config

    rows = pd.DataFrame({
        "ra": [10.0, 70.0, 130.0, 190.0],
        "dec": [0.0, 0.0, 0.0, 0.0],
        "ebv": [0.05, 0.10, 0.15, 0.20],
        "object_id": [f"obj-{i}" for i in range(4)],
    })
    catalog = from_dataframe(rows, catalog_name="north", lowest_order=1, highest_order=1, partition_rows=1)
    spec = {
        "anchors": [{
            "name": "north", "draw_weight": 1, "repo": "offline/north",
            "decoder": "scalars", "scalar_columns": {"ebv": "ebv"},
        }],
        "catalogs": [],
        "partitions_per_chunk": 1,
    }
    config = AstroPT3Config(modalities=[m for m in DEFAULT_MODALITIES if m["name"] == "ebv"])
    monkeypatch.setattr(catalog_stream, "LocalCluster", LocalCluster)
    monkeypatch.setattr(catalog_stream, "open_catalog", lambda url, **kw: catalog)
    dataset = PackedMicroBatches(config, 1, 16, catalog_stream=spec, echo_factor=2, seed=3)
    with closing(iter(dataset)) as iterator:
        batches = [next(iterator) for _ in range(3)]
    assert [batch[ECHO_METADATA] for batch in batches] == [(0, 2), (1, 2), (0, 2)]
    assert all(batch["ebv_mask"].any() for batch in batches)
    assert not any(t.name == "astropt3-draw-prefetch" and t.is_alive() for t in threading.enumerate())


def test_draw_lookahead_early_close_cancels_retry_wait(monkeypatch):
    """Closing early during retry backoff wakes the prefetch thread without reopening."""
    import time
    from contextlib import contextmanager, nullcontext

    import nested_pandas as npd

    from astropt3.configuration_astropt3 import DEFAULT_MODALITIES, AstroPT3Config

    spec = {
        "anchors": [{
            "name": "north", "draw_weight": 1, "repo": "offline/north",
            "decoder": "scalars", "scalar_columns": {"ebv": "ebv"},
        }],
        "catalogs": [],
        "partitions_per_chunk": 1,
    }
    config = AstroPT3Config(modalities=[m for m in DEFAULT_MODALITIES if m["name"] == "ebv"])
    frame = npd.NestedFrame({"object_id": ["obj-0"], "ebv": [0.1]})
    in_backoff = threading.Event()
    clusters = 0

    @contextmanager
    def fake_cluster(**kw):
        nonlocal clusters
        clusters += 1
        yield object()

    class FlakyStream:
        npartitions = 1

        def __init__(self, *args, **kwargs):
            pass

        def __iter__(self):
            yield frame
            raise OSError("transient blip")

    monkeypatch.setattr(catalog_stream, "LocalCluster", fake_cluster)
    monkeypatch.setattr(catalog_stream, "Client", lambda *a: nullcontext())
    monkeypatch.setattr(catalog_stream, "open_catalog", lambda *a, **k: object())
    monkeypatch.setattr(catalog_stream, "InfiniteStream", FlakyStream)
    dataset = PackedMicroBatches(config, 1, 16, catalog_stream=spec, echo_factor=2, seed=3)
    orig_draws = dataset.catalog_stream.draws

    def spy_draws(*, stop=None, **kwargs):
        assert stop is not None
        orig_wait = stop.wait

        def tracked_wait(timeout=None):
            in_backoff.set()
            return orig_wait(timeout)

        monkeypatch.setattr(stop, "wait", tracked_wait)
        return orig_draws(stop=stop, **kwargs)

    monkeypatch.setattr(dataset.catalog_stream, "draws", spy_draws)
    with closing(iter(dataset)) as iterator:
        assert next(iterator)[ECHO_METADATA] == (0, 2)
        assert in_backoff.wait(timeout=2.0), "draw 1 did not enter retry backoff"
        closed_at = time.perf_counter()
    assert time.perf_counter() - closed_at < 1.0
    assert clusters == 1
    assert not any(t.name == "astropt3-draw-prefetch" and t.is_alive() for t in threading.enumerate())


def test_draw_lookahead_keeps_dataset_picklable_and_isolates_iterators(tiny_config, records, monkeypatch):
    """Active iterators leave the dataset picklable and isolate stop events and epochs."""
    import pickle

    picklable = FiniteDraws(
        tiny_config, 1, 300, catalog_stream=TINY_CATALOG_STREAM,
        draws=[[records[0]], [records[1]]], echo_factor=2, seed=3,
    )
    with closing(iter(picklable)) as iterator:
        assert next(iterator)[ECHO_METADATA] == (0, 2)
        assert pickle.loads(pickle.dumps(picklable)).echo_factor == 2

    dataset = PackedMicroBatches(
        tiny_config, 1, 300, catalog_stream=TINY_CATALOG_STREAM, echo_factor=2, seed=3
    )
    stops: list[threading.Event] = []
    lock = threading.Lock()

    def fake_draws(*, stop=None, **kwargs):
        assert stop is not None
        with lock:
            epoch = len(stops) + 1
            stops.append(stop)
        yield epoch, iter([records[0]])
        stop.wait(timeout=5.0)

    monkeypatch.setattr(dataset.catalog_stream, "draws", fake_draws)
    with closing(iter(dataset)) as first, closing(iter(dataset)) as second:
        batch_first = next(first)
        batch_second = next(second)
        assert batch_first[ECHO_METADATA] == (0, 2)
        assert batch_second[ECHO_METADATA] == (0, 2)
        _assert_tensors_equal(batch_first, _pack(tiny_config, [[records[0]]], 300, epoch=1))
        _assert_tensors_equal(batch_second, _pack(tiny_config, [[records[0]]], 300, epoch=2))
        assert dataset._epoch == 0
        assert len(stops) == 2 and stops[0] is not stops[1]
        first.close()
        assert stops[0].is_set() and not stops[1].is_set()
    assert stops[1].is_set()


def test_draw_lookahead_stops_catalog_open_and_after_map_rows(monkeypatch):
    """Stop halts catalog opening and skips yielding draw 1 after map_rows."""
    from contextlib import nullcontext

    import nested_pandas as npd

    from astropt3.configuration_astropt3 import DEFAULT_MODALITIES, AstroPT3Config

    two_anchor_spec = {
        "anchors": [
            {
                "name": "north", "draw_weight": 1, "repo": "offline/north",
                "decoder": "scalars", "scalar_columns": {"ebv": "ebv"},
            },
            {
                "name": "south", "draw_weight": 1, "repo": "offline/south",
                "decoder": "scalars", "scalar_columns": {
                    "flux_g": "flux_g", "flux_r": "flux_r", "flux_z": "flux_z",
                },
            },
        ],
        "catalogs": [],
        "partitions_per_chunk": 1,
    }
    two_config = AstroPT3Config(
        modalities=[m for m in DEFAULT_MODALITIES if m["name"] in {"ebv", "photometry"}]
    )
    stop = threading.Event()
    opened: list[str] = []

    def open_and_stop(url, **kwargs):
        opened.append(url)
        stop.set()
        return object()

    monkeypatch.setattr(catalog_stream, "LocalCluster", lambda **kw: nullcontext())
    monkeypatch.setattr(catalog_stream, "Client", lambda *a: nullcontext())
    monkeypatch.setattr(catalog_stream, "open_catalog", open_and_stop)
    stream = catalog_stream.CatalogStream(two_anchor_spec, two_config)
    assert list(stream.draws(seed=0, rank=0, worker_id=0, stop=stop)) == []
    assert len(opened) == 1

    single_spec = {
        "anchors": [{
            "name": "north", "draw_weight": 1, "repo": "offline/north",
            "decoder": "scalars", "scalar_columns": {"ebv": "ebv"},
        }],
        "catalogs": [],
        "partitions_per_chunk": 1,
    }
    single_config = AstroPT3Config(modalities=[m for m in DEFAULT_MODALITIES if m["name"] == "ebv"])
    frames = [
        npd.NestedFrame({"object_id": ["obj-0"], "ebv": [0.1]}),
        npd.NestedFrame({"object_id": ["obj-1"], "ebv": [0.2]}),
    ]
    in_decode = threading.Event()
    release_decode = threading.Event()

    class TwoFrameStream:
        npartitions = 2

        def __init__(self, *args, **kwargs):
            pass

        def __iter__(self):
            return iter(frames)

    monkeypatch.setattr(catalog_stream, "open_catalog", lambda *a, **k: object())
    monkeypatch.setattr(catalog_stream, "InfiniteStream", TwoFrameStream)
    dataset = PackedMicroBatches(single_config, 1, 16, catalog_stream=single_spec, echo_factor=2, seed=3)
    orig_draws = dataset.catalog_stream.draws
    yielded_epochs: list[int] = []

    def spy_draws(*, stop=None, **kwargs):
        assert stop is not None
        orig_set = stop.set

        def release_on_set():
            orig_set()
            release_decode.set()

        monkeypatch.setattr(stop, "set", release_on_set)
        for epoch, draw_records in orig_draws(stop=stop, **kwargs):
            yielded_epochs.append(epoch)
            yield epoch, draw_records

    monkeypatch.setattr(dataset.catalog_stream, "draws", spy_draws)
    star = dataset.catalog_stream.stars[0]
    original_decode = star.decode_row
    calls = 0

    def gated_decode(mapped, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            in_decode.set()
            assert release_decode.wait(timeout=5.0)
        return original_decode(mapped, **kwargs)

    monkeypatch.setattr(star, "decode_row", gated_decode)
    with closing(iter(dataset)) as iterator:
        assert next(iterator)[ECHO_METADATA] == (0, 2)
        assert in_decode.wait(timeout=2.0), "draw 1 did not enter map_rows"
    assert yielded_epochs == [0]
    assert not any(t.name == "astropt3-draw-prefetch" and t.is_alive() for t in threading.enumerate())


@pytest.mark.parametrize("factor", [1, 3])
def test_empty_draw_helper(tiny_config, factor):
    assert list(echo_draw([], tiny_config, echo_factor=factor, seed=0)) == []


def test_empty_and_tiny_draws_emit_only_nonempty_padded_tails(tiny_config, records):
    draws = [[], [_only(records[0], "image")], [], [_only(records[1], "spectrum")], []]
    dataset = FiniteDraws(
        tiny_config, 2, 200, catalog_stream=TINY_CATALOG_STREAM, draws=draws, echo_factor=2
    )
    batches = list(dataset)
    assert len(batches) == 4
    assert dataset.fetched == list(range(5))
    for batch in batches:
        assert batch["input_ids"].shape == (2, 200)
        assert int((batch["input_ids"] == BOS_ID).sum()) == 1
        assert (batch["input_ids"][1] == PAD_ID).all()
        assert (batch["position_ids"][1] == 0).all()
    assert sum(bool(batch["legacy_north_g_mask"].any()) for batch in batches) == 2
    assert sum(bool(batch["spectra_mask"].any()) for batch in batches) == 2
    assert list(FiniteDraws(
        tiny_config, 2, 200, catalog_stream=TINY_CATALOG_STREAM, draws=[[], []], echo_factor=3
    )) == []


@pytest.mark.parametrize("kwargs", [{}, {"echo_factor": 1}])
def test_factor_one_preserves_streaming_across_draw_boundaries(tiny_config, records, kwargs):
    records = [_only(record, "image") for record in records[:3]]
    dataset = FiniteDraws(
        tiny_config, 1, 300, catalog_stream=TINY_CATALOG_STREAM,
        draws=[[records[0]], records[1:]], **kwargs,
    )
    batches = list(dataset)
    assert len(batches) == 1  # Existing infinite-stream path does not flush a finite tail.
    assert ECHO_METADATA not in batches[0]
    _assert_tensors_equal(batches[0], _pack(tiny_config, [records[:2]], 300))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("num_workers", [0, 1])
def test_worker_metadata_is_stripped_with_telemetry_off_or_on(
    tiny_config, records, enabled, num_workers, monkeypatch, tmp_path
):
    if enabled:
        monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))
    draw = [dict(_only(records[0], "image"), anchor_path="north"),
            dict(_only(records[1], "spectrum"), anchor_path="south", anchor=None),
            dict(records[2], anchor_path="south")]
    dataset = FiniteDraws(
        tiny_config, 1, 271, catalog_stream=TINY_CATALOG_STREAM,
        draws=[draw], echo_factor=3, seed=7,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=None, num_workers=num_workers,
        multiprocessing_context="spawn" if num_workers else None,
    )
    wrapped = telemetry.instrument(loader, echo_factor=3)
    assert isinstance(wrapped, telemetry.TelemetryLoader)
    assert wrapped.dataset is dataset
    assert wrapped.num_workers == num_workers
    seen = Counter()
    for batch in wrapped:
        assert ECHO_METADATA not in batch and telemetry.ANCHOR_METADATA not in batch
        assert all(isinstance(value, torch.Tensor) and value.device.type == "cpu" for value in batch.values())
        key = _payload_key(batch)
        index = seen[key]
        seen[key] += 1
        record = telemetry.drain_step()
        if not enabled:
            assert record["micro_batches"] == record["tokens_total"] == 0
            continue
        assert record["echo_index"] == index
        assert record["echo_factor"] == 3
        assert record["micro_batches"] == 1
        assert record["tokens_total"] == 271
        assert record["tokens_nonpad"] == int((batch["input_ids"] != PAD_ID).sum())
        assert record["rows"] == 1
        anchor = "south" if batch["spectra_mask"].any() else "north"
        assert record["anchor_counts"] == {anchor: {"objects": 1, "tokens_nonpad": record["tokens_nonpad"]}}
        assert record["fresh_anchor_counts"] == (record["anchor_counts"] if index == 0 else {})
        assert record["replayed_anchor_counts"] == (record["anchor_counts"] if index else {})
        assert record["loader_wait_s"] >= 0
        for prefix, include in (("fresh", index == 0), ("replayed", index > 0)):
            for field in ("micro_batches", "tokens_nonpad", "rows"):
                assert record[f"{prefix}_{field}"] == (record[field] if include else 0)
            for field, suffix in (("loss_tokens", "_mask"), ("target_values", "_values")):
                counts = {
                    name.removesuffix(suffix): int(value.sum()) if suffix == "_mask" else value.numel()
                    for name, value in batch.items() if name.endswith(suffix) and value.numel()
                }
                counts = {name: count for name, count in counts.items() if count}
                assert record[field] == counts
                assert {name: count for name, count in record[f"{prefix}_{field}"].items() if count} == (
                    counts if include else {}
                )
    assert len(seen) == 3
    assert set(seen.values()) == {3}


def test_telemetry_accumulates_actual_fresh_and_replayed_batches(tiny_config, records, monkeypatch, tmp_path):
    monkeypatch.setenv(telemetry.TELEMETRY_DIR_ENV, str(tmp_path))
    bases = [_pack(tiny_config, [[record]], 300) for record in records[:3]]
    batches = echo_draw(bases, tiny_config, echo_factor=3, seed=42)
    assert len(list(telemetry.instrument(batches, echo_factor=3))) == 9
    record = telemetry.drain_step()
    for field in ("micro_batches", "tokens_nonpad", "rows"):
        assert record[field] == record[f"fresh_{field}"] + record[f"replayed_{field}"]
        assert record[f"replayed_{field}"] == 2 * record[f"fresh_{field}"]
    assert record["fresh_micro_batches"] == 3
    for field in ("loss_tokens", "target_values"):
        for name, count in record[field].items():
            assert count == 3 * record[f"fresh_{field}"][name]
            assert record[f"replayed_{field}"][name] == 2 * record[f"fresh_{field}"][name]


@pytest.mark.parametrize("factor", [0, -1, True, False, 1.5, "2", None])
def test_invalid_factors_fail_before_data_open(tiny_config, factor):
    with pytest.raises(ValueError, match="positive integer"):
        list(echo_draw([], tiny_config, echo_factor=factor, seed=0))
    with pytest.raises(ValueError, match="positive integer"):
        PackedMicroBatches(
            tiny_config, 1, 200, catalog_stream=TINY_CATALOG_STREAM, echo_factor=factor
        )
    with pytest.raises(ValueError, match="positive integer"):
        build_astropt3_dataloader(SimpleNamespace(echo_factor=factor), object(), 1, 200, 0, 1)


def test_dp_ranks_echo_their_draws_independently(tiny_config, records, monkeypatch):
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: None)
    exposures = {}
    for rank in (0, 1):
        dataset = FiniteDraws(
            tiny_config, 1, 300, catalog_stream=TINY_CATALOG_STREAM,
            draws=[records], echo_factor=3, seed=7, rank=rank,
        )
        delivered = list(dataset)
        # payload identity: echoes reorder spans in input_ids but never touch values
        exposures[rank] = [float(batch["legacy_north_g_values"].sum()) for batch in delivered]
        assert len(set(exposures[rank])) == len(delivered) // 3 > 1
        assert set(Counter(exposures[rank]).values()) == {3}  # each batch exactly N times per rank
    assert sorted(exposures[0]) == sorted(exposures[1])
    assert exposures[0] != exposures[1]  # rank-seeded shuffles: no cross-rank coordination needed


@pytest.mark.parametrize("factor", [None, 1, 3])
def test_builder_wires_echo_factor(tiny_config, factor):
    args = SimpleNamespace(catalog_stream=TINY_CATALOG_STREAM)
    if factor is not None:
        args.echo_factor = factor
    loader = build_astropt3_dataloader(args, tiny_config, 1, 200, 0, 1)
    assert loader.dataset.echo_factor == (factor or 1)
    assert isinstance(loader, telemetry.TelemetryLoader) == (factor == 3)


@pytest.mark.parametrize(
    "in_worker,factor,expect_shared",
    [(True, 2, True), (True, 1, False), (False, 2, False)],
)
def test_worker_echo_preshares_cpu_tensors_before_first_yield(
    tiny_config, records, monkeypatch, in_worker, factor, expect_shared
):
    monkeypatch.setattr(
        torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=0) if in_worker else None
    )
    base = _pack(tiny_config, [[records[0]]], 300)
    base[telemetry.ANCHOR_METADATA] = {"north": {"objects": 1, "tokens_nonpad": 10}}
    first = next(echo_draw([base], tiny_config, echo_factor=factor, seed=0))
    assert first[telemetry.ANCHOR_METADATA] == base[telemetry.ANCHOR_METADATA]
    for value in base.values():
        if isinstance(value, torch.Tensor) and value.untyped_storage().nbytes() > 0:
            assert value.is_shared() is expect_shared


def test_worker_echo_queue_feed_keeps_base_storage_pinned(tiny_config, records, monkeypatch):
    import multiprocessing

    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=0))
    q = multiprocessing.get_context("spawn").Queue()
    try:
        for round_idx in range(25):
            base = _pack(tiny_config, [[records[0]]] * 4, 4096)
            stream = echo_draw([base], tiny_config, echo_factor=2, seed=round_idx)
            first = next(stream)
            ptrs = {k: v.data_ptr() for k, v in base.items() if isinstance(v, torch.Tensor)}
            q.put(first)
            replay = next(stream)  # runs reshuffle_spans concurrently with Queue._feed
            q.put(replay)
            q.get()
            q.get()
            for k, ptr in ptrs.items():
                assert base[k].data_ptr() == ptr, k
    finally:
        q.close()
        q.join_thread()
