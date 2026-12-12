"""Exactness pins for the non-empty vector-index tail merge.

A row written after a contiguous index is built is not in the file. The merge
therefore walks the scan window row by row and copies every chunk, including the
chunks no tail row lands in. The fast paths pinned here are allowed to exist only
because they produce the same merged rows and the same matrix bytes: the merge
slots are vectorised when every tail timestamp can be compared exactly as a
fixed-width byte string, and a chunk with no tail row is still a slice of the
file when its index positions are contiguous.
"""

import random
from types import SimpleNamespace

import numpy as np
import pytest

from cpersona import vector


def _index(rows, dim=4):
    """A minimal index object: ids, fixed-width created_at and float32 rows."""
    ids = np.array([row[0] for row in rows], dtype=np.int64)
    created = np.array([row[1].encode("ascii") for row in rows], dtype="S19")
    rng = np.random.default_rng(5150)
    embeddings = rng.standard_normal((len(rows), dim)).astype(np.float32)
    return SimpleNamespace(ids=ids, created_at=created, embeddings=embeddings, dim=dim)


def _rows(n, *, start_id=1, second_modulo=8):
    """An index-ordered row set: created_at DESC, id ASC, with deliberate ties."""
    rows = []
    for i in range(n):
        rows.append((start_id + i, f"2026-03-01 00:00:{second_modulo - (i % (second_modulo + 1)):02d}"))
    return sorted(rows, key=lambda row: (row[1], -row[0]), reverse=True)


def _tail_row(mem_id, created_at, dim=4):
    blob = np.arange(dim, dtype=np.float32).tobytes()
    return (mem_id, created_at, blob, len(blob))


def _walked(index, positions, tail, scan_limit, scan_offset, monkeypatch):
    """The shipped walk, regardless of whether the vectorised helper exists."""
    monkeypatch.setattr(vector, "_tail_merge_slots", lambda *args, **kwargs: None)
    try:
        return vector._interleave_index_and_tail(
            index, positions, tail, scan_limit, scan_offset=scan_offset
        )
    finally:
        monkeypatch.undo()


def test_the_vectorised_merge_is_the_walk_for_seeded_orderings(monkeypatch):
    rng = random.Random(329)
    for case in range(300):
        rows = _rows(rng.randrange(0, 35))
        index = _index(rows)
        positions = np.array([i for i in range(len(rows)) if rng.random() < 0.8], dtype=np.int64)
        tail_rows = []
        for _ in range(rng.randrange(1, 8)):
            stamp = f"2026-03-01 00:00:{rng.randrange(9):02d}"
            # Ids outside the index row set: the two runs are disjoint, as they
            # are in the real read, and equal timestamps still test the id tie-break.
            tail_rows.append((1000 + rng.randrange(200), stamp))
        tail_rows.sort(key=lambda row: (row[1], -row[0]), reverse=True)
        tail = [_tail_row(mem_id, stamp) for mem_id, stamp in tail_rows]
        scan_limit = rng.randrange(1, 30)
        scan_offset = rng.randrange(0, 8)

        expected = _walked(index, positions, tail, scan_limit, scan_offset, monkeypatch)
        actual = vector._interleave_index_and_tail(
            index, positions, tail, scan_limit, scan_offset=scan_offset
        )
        assert actual == expected, (case, rows, tail_rows, positions, scan_limit, scan_offset)


@pytest.mark.parametrize(
    "created_at",
    [
        "2026-03-01T00:00:05",  # noncanonical but exactly the width
        "2026-03-01 00:00:0 ",  # a significant trailing space
        "2026-03-01 00:00:0\x00",  # a NUL is a byte like any other once the width is exact
        "2026-03-01 00:0é  ",  # exactly 19 UTF-8 bytes, with a high bit set
    ],
)
def test_a_fixed_width_tail_time_is_vectorised_and_exact(created_at, monkeypatch):
    assert len(created_at.encode("utf-8")) == 19
    rows = _rows(8)
    index = _index(rows)
    positions = np.arange(len(rows), dtype=np.int64)
    tail = [_tail_row(1000, created_at)]
    assert vector._tail_merge_slots(index, positions, tail, 10) is not None
    assert vector._interleave_index_and_tail(index, positions, tail, 10) == _walked(
        index, positions, tail, 10, 0, monkeypatch
    )


@pytest.mark.parametrize(
    "created_at",
    [
        "1",  # shorter than the fixed width: byte-prefix comparison is not fixed-width comparison
        "2026-03-01 00:00:05.123",  # longer than the fixed width
    ],
)
def test_a_tail_time_without_the_fixed_width_uses_the_walk(created_at):
    rows = _rows(5)
    index = _index(rows)
    positions = np.arange(len(rows), dtype=np.int64)
    tail = [_tail_row(1000, created_at)]
    assert vector._tail_merge_slots(index, positions, tail, 10) is None


def test_a_chunk_without_a_tail_row_is_a_view_and_scores_like_the_copy(monkeypatch):
    rows = _rows(20)
    dim = 8
    index = _index(rows, dim)
    positions = np.arange(len(rows), dtype=np.int64)
    tail = [
        _tail_row(1001, "2026-03-01 00:00:12", dim),
        _tail_row(1000, "2026-03-01 00:00:11", dim),
    ]
    scan_limit = 20
    monkeypatch.setattr(vector, "VECTOR_SCAN_CHUNK_ROWS", 7)
    query = np.arange(dim, dtype=np.float32) / dim

    seen = []
    real_cosine = vector._cosine_matrix

    def recording(query_vec, mat):
        seen.append((int(mat.shape[0]), bool(np.shares_memory(mat, index.embeddings))))
        return real_cosine(query_vec, mat)

    monkeypatch.setattr(vector, "_cosine_matrix", recording)
    merged_ids, similarities = vector._score_merged_window(
        index, positions, tail, scan_limit, dim, query
    )

    assert merged_ids[:2] == [1001, 1000]
    bounds = vector._scan_chunk_bounds(scan_limit, 7)
    assert seen == [(hi - lo, lo != 0) for lo, hi in bounds], seen

    # The reference is the same chunks built by the unconditional copier. The
    # view chunks must hand the matmul the same bytes in the same shapes, bit for bit.
    merged_ids_ref, from_index, index_slots, from_tail = vector._window_selection(
        index, positions, tail, scan_limit
    )
    reference = np.concatenate([
        vector._cosine_matrix(
            query,
            vector._window_rows(index, from_index, index_slots, from_tail, lo, hi, dim),
        )
        for lo, hi in bounds
    ])
    assert merged_ids == merged_ids_ref
    assert similarities.tobytes() == reference.tobytes()


def test_a_chunk_made_scattered_by_the_selection_stays_a_copy(monkeypatch):
    rows = _rows(20)
    dim = 8
    index = _index(rows, dim)
    positions = np.arange(0, len(rows), 2, dtype=np.int64)  # a gap at every row
    tail = [_tail_row(1000, "2026-03-01 00:00:12", dim)]
    monkeypatch.setattr(vector, "VECTOR_SCAN_CHUNK_ROWS", 7)
    query = np.arange(dim, dtype=np.float32) / dim

    seen = []
    real_cosine = vector._cosine_matrix

    def recording(query_vec, mat):
        seen.append(bool(np.shares_memory(mat, index.embeddings)))
        return real_cosine(query_vec, mat)

    monkeypatch.setattr(vector, "_cosine_matrix", recording)
    vector._score_merged_window(index, positions, tail, len(positions) + 1, dim, query)
    assert seen and not any(seen), "a scattered chunk cannot be a slice of the file"
