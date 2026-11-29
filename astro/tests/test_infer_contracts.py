"""Regression checks for the public inference and interchange contracts."""

import pyarrow.parquet as pq
import pytest

from astropt3.infer import save_records_parquet, save_table_parquet


@pytest.mark.parametrize("writer", [save_records_parquet, save_table_parquet])
@pytest.mark.parametrize("reverse", [False, True])
def test_parquet_keeps_sparse_columns(tmp_path, writer, reverse):
    rows = [{"object_id": "a", "image_score": 1}, {"object_id": "b", "spectrum_score": 2}]
    if reverse:
        rows.reverse()
    table = pq.read_table(writer(rows, tmp_path / "sparse.parquet"))
    assert table.to_pylist() == [
        {"image_score": None, "spectrum_score": None, **row} for row in rows
    ]
