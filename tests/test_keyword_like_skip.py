"""The memory keyword arm skips its LIKE fallback only when the fallback cannot find a row.

A recall whose full-text expression matches no row in scope ran the LIKE fallback,
and a contains-pattern matches no index: SQLite reads every row in scope to find
nothing. On a 30,000-row store of real-length text the fallback was most of a no-hit
recall's time.

The fallback is redundant in one case. Every phrase of the expression is cut from the
query, and the trigram index folds ASCII case as LIKE does, so a row holding the query
holds each phrase and the MATCH would have returned it. That holds when the expression
has a phrase from the query (it is not empty), the MATCH ran (the index answered), no
extra term adds a pattern of its own, and the query holds no NUL (SQLite ends a LIKE
pattern at a NUL, so the pattern no longer holds the phrases).

The oracle below is the arm with full-text search turned off, which is the LIKE
fallback alone: wherever the full-text arm returns no ranked row, it must return what
the LIKE fallback returns.
"""

import random
import sqlite3

import pytest
import pytest_asyncio

from cpersona import memory_handlers as mh
from cpersona import session
from cpersona.database import get_db

AGENT = "agent.like-skip"
OTHER = "agent.like-skip-other"
STAMP = "2026-01-01T00:00:00+00:00"

CORPUS = [
    "the kestrel nests on the tower",
    "release ok",
    "status (ok) reported",
    "wait...",
    "パンを焼く",
    "猫が好き",
    "äpfel und birnen",
    "the deploy ends with a",
    "cve-2024-3094 was a backdoor",
    "100% of the rows, not 100x",
    "path a\\b and snake_case",
    "猫\u3000記憶",
    "Mixed CASE Words",
]
# Held by another agent only: a phrase in the index that the scope never reaches.
OTHER_CORPUS = ["the wombat kayak lives elsewhere"]


class _Recorder:
    """The arm's connection, recording each statement; MATCH can be made to fail."""

    def __init__(self, db, fail_match=False):
        self._conn = db
        self._fail_match = fail_match
        self.statements: list[str] = []

    async def execute_fetchall(self, sql, params=()):
        self.statements.append(sql)
        if self._fail_match and " MATCH ?" in sql:
            raise sqlite3.OperationalError("no such table: memories_fts")
        return await self._conn.execute_fetchall(sql, params)

    def like_statements(self) -> int:
        return sum("content LIKE ?" in sql for sql in self.statements)


@pytest_asyncio.fixture
async def corpus():
    session.reset_pauses_for_tests()
    db = await get_db()

    async def wipe():
        for agent in (AGENT, OTHER):
            await db.execute("DELETE FROM memories WHERE agent_id = ?", (agent,))
        await db.commit()

    await wipe()
    for agent, contents in ((AGENT, CORPUS), (OTHER, OTHER_CORPUS)):
        await db.executemany(
            "INSERT INTO memories (agent_id, content, source, timestamp) VALUES (?, ?, '{}', ?)",
            [(agent, c, STAMP) for c in contents],
        )
    await db.commit()
    yield db
    await wipe()


def _shape(rows):
    return [(r["id"], r["content"], r["_bm25"] is None) for r in rows]


async def _arm_and_like_only(db, monkeypatch, query, extra_terms=None, rank_only=False):
    arm = await mh._search_memories_keyword(db, AGENT, query, 10, extra_terms=extra_terms, rank_only=rank_only)
    with monkeypatch.context() as m:
        m.setattr(mh, "FTS_ENABLED", False)
        like = await mh._search_memories_keyword(db, AGENT, query, 10, extra_terms=extra_terms)
    return arm, like


# --------------------------------------------------------------------------
# the redundant statement is not run
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("rank_only", [False, True], ids=["whole", "rank_only"])
@pytest.mark.parametrize("query", ["wombat kayak", "WOMBAT", "鰻丼の特上", "(zebra), crossing?"])
async def test_a_query_whose_phrases_match_nothing_runs_no_like_statement(corpus, query, rank_only):
    db = _Recorder(corpus)
    rows = await mh._search_memories_keyword(db, AGENT, query, 10, rank_only=rank_only)
    assert rows == []
    assert any(" MATCH ?" in sql for sql in db.statements), "the full-text expression was not run"
    assert db.like_statements() == 0, "the LIKE scan ran for a query its MATCH already answered"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "extra_terms", "fail_match", "expected"),
    [
        pytest.param("ok", None, False, ["status (ok) reported", "release ok"], id="no-phrase"),
        pytest.param("wombat", ["ok"], False, ["status (ok) reported", "release ok"], id="short-extra-term"),
        pytest.param("a\x00 wombat", None, False, ["the deploy ends with a"], id="nul-in-a-dropped-token"),
        pytest.param("kestrel", None, True, ["the kestrel nests on the tower"], id="match-unavailable"),
    ],
)
async def test_the_like_statement_still_runs_where_match_cannot_answer(corpus, query, extra_terms, fail_match, expected):
    db = _Recorder(corpus, fail_match=fail_match)
    rows = await mh._search_memories_keyword(db, AGENT, query, 10, extra_terms=extra_terms)
    assert db.like_statements() == 1
    assert [r["content"] for r in rows] == expected
    assert all(r["_bm25"] is None for r in rows)


# --------------------------------------------------------------------------
# the arm's answer is the fallback's wherever the full-text arm ranks nothing
# --------------------------------------------------------------------------

MATRIX = [
    # ASCII shorter than a trigram, in either case and with spaces around it
    ("ok", None),
    ("OK", None),
    (" ok", None),
    ("a ok", None),
    # CJK runs shorter than a trigram, and a run split by an ideographic space
    ("パン", None),
    ("猫", None),
    ("猫\u3000記憶", None),
    # punctuation stripped to nothing, or to a term shorter than a trigram
    ("...", None),
    ("(ok)", None),
    ("ok?", None),
    # LIKE wildcards in the query are literal
    ("100%", None),
    ("e_c", None),
    ("a\\b", None),
    ("%", None),
    # covered queries with no row in scope, ASCII, case, CJK, punctuation
    ("wombat kayak", None),
    ("WOMBAT", None),
    ("鰻丼の特上", None),
    ("(zebra), crossing?", None),
    ("wombat  kayak", None),
    # covered queries whose phrases match: the full-text arm answers
    ("kestrel", None),
    ("KESTREL", None),
    ("nests on the", None),
    ("mixed case", None),
    ("ÄPFEL", None),
    ("CVE-2024-3094.", None),
    # a NUL: in a dropped token (MATCH runs), inside a phrase (MATCH fails)
    ("a\x00 wombat", None),
    ("kestrel\x00nests", None),
    # extra terms
    ("wombat", ["ok"]),
    ("wombat", ["kestrel"]),
    ("ok", ["wombat"]),
    ("wombat", ["zebra"]),
    ("q" * 300, ["ok"]),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("rank_only", [False, True], ids=["whole", "rank_only"])
@pytest.mark.parametrize(("query", "extra_terms"), MATRIX, ids=[repr(q[:24]) + repr(e) for q, e in MATRIX])
async def test_the_arm_returns_the_fallbacks_rows_whenever_fts_ranks_none(corpus, monkeypatch, query, extra_terms, rank_only):
    arm, like = await _arm_and_like_only(corpus, monkeypatch, query, extra_terms, rank_only)
    if any(r["_bm25"] is not None for r in arm):
        assert all(r["_bm25"] is not None for r in arm), "ranked and unranked rows were merged"
        return
    assert _shape(arm) == _shape(like)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "extra_terms", "expected"),
    [
        ("ok", None, ["status (ok) reported", "release ok"]),
        ("パン", None, ["パンを焼く"]),
        ("...", None, ["wait..."]),
        ("100%", None, ["100% of the rows, not 100x"]),
        ("a\x00 wombat", None, ["the deploy ends with a"]),
        ("wombat", ["ok"], ["status (ok) reported", "release ok"]),
    ],
)
async def test_the_matrix_reaches_rows_only_the_fallback_finds(corpus, monkeypatch, query, extra_terms, expected):
    """The comparison above proves nothing for a case where both sides are empty."""
    arm, _ = await _arm_and_like_only(corpus, monkeypatch, query, extra_terms)
    assert [r["content"] for r in arm] == expected


# --------------------------------------------------------------------------
# seeded property: the arm never loses a row the fallback finds
# --------------------------------------------------------------------------

PIECES = [
    "alpha", "Beta", "GAMMA", "cve-2024-3094", "bug_183", "100%", "a.b", "a\\b",
    "ok", "xy", "a", "I",
    "パンケーキ", "記憶", "猫", "日本語の文章",
    "Äpfel", "äpfel", "Σίσυφος",
    "...", "(", ")", ",", "?", '"', "'", "%", "_",
]
SEPARATORS = [" ", "  ", "\t", "\u3000", ""]


def _flip_ascii_case(rng, text):
    return "".join(c.swapcase() if c.isascii() and c.isalpha() and rng.random() < 0.3 else c for c in text)


def _random_text(rng, low, high):
    return "".join(rng.choice(PIECES) + rng.choice(SEPARATORS) for _ in range(rng.randint(low, high))).strip()


def _random_queries(rng, docs, n):
    for _ in range(n):
        kind = rng.randrange(3)
        if kind == 0:
            doc = rng.choice(docs)
            start = rng.randrange(len(doc))
            yield _flip_ascii_case(rng, doc[start : start + rng.randint(1, 20)])
        elif kind == 1:
            yield _random_text(rng, 1, 4)
        else:
            yield "".join(rng.choice(["...", "(", ")", " ", "?", "ok", "猫"]) for _ in range(rng.randint(1, 4)))


@pytest.mark.asyncio
async def test_seeded_queries_never_lose_a_row_the_fallback_finds(monkeypatch):
    session.reset_pauses_for_tests()
    db = await get_db()
    agent = "agent.like-skip-property"
    rng = random.Random(20261212)
    docs = [_random_text(rng, 2, 10) for _ in range(120)]
    await db.execute("DELETE FROM memories WHERE agent_id = ?", (agent,))
    await db.executemany(
        "INSERT INTO memories (agent_id, content, source, timestamp) VALUES (?, ?, '{}', ?)",
        [(agent, d, STAMP) for d in docs],
    )
    await db.commit()
    try:
        empty_cases = fallback_cases = 0
        for query in _random_queries(rng, docs, 400):
            if not query.strip():
                continue
            arm = await mh._search_memories_keyword(db, agent, query, 10)
            with monkeypatch.context() as m:
                m.setattr(mh, "FTS_ENABLED", False)
                like = await mh._search_memories_keyword(db, agent, query, 10)
            if like:
                assert arm, f"the arm lost the fallback's rows for {query!r}"
            if not any(r["_bm25"] is not None for r in arm):
                assert _shape(arm) == _shape(like), query
                fallback_cases += bool(like)
                empty_cases += not like
        assert fallback_cases >= 20 and empty_cases >= 20, (fallback_cases, empty_cases)
    finally:
        await db.execute("DELETE FROM memories WHERE agent_id = ?", (agent,))
        await db.commit()
