"""Several writes in one request: the write route of the versioned API.

A program that brings many records into a store (``cpersona import`` first)
sends them a batch at a time instead of one tool call each. A batch is a list of
operations, and each one runs the tool a client would have called for it:

- ``add`` runs ``store``,
- ``update`` runs ``update_memory``,
- ``delete`` runs ``delete_memory``.

Each call goes through the tool's own handler as the server holds it, so the
access table, a paused session, the content rules and the duplicate checks apply
to a batch exactly as they apply to the tools. There is no second way to write.

A request that is not well formed runs nothing: every operation is read, and
checked against its tool's argument schema, before the first one runs. After
that each operation is committed by itself, in order, and answered in its place
with what its tool answered. One the store refuses (a duplicate, a locked or
missing row) does not stop the ones after it, as it would not have between tool
calls.

With ``dry_run`` nothing is written. Each operation runs its tool up to the point
where the write would start (``session.PREVIEW``), so the answer is the one the
write's own checks give: whether an added record is new, a duplicate or refused,
and whether an updated or deleted row is there, the caller's and unlocked. No
embedding is computed.

A real batch made only of adds can still pay for one embedding request per row.
When those rows write local blobs, each window of eight adds is first previewed
through the same store handlers, and only the texts whose own checks answer
``would_store`` are embedded in one request. The window then runs normally, one
operation at a time. The write verdicts, operation order, commits and non-vector
row fields do not change. The embedding bytes are the backend's answer to the
multi-text request, and the embedding contract does not require them to be
bitwise identical to one-text requests. The explicit privacy tradeoff is that,
once that request is made, up to the whole eight-text window can already have
been exposed even if none of it is ultimately stored: a pause or duplicate can
be created concurrently, the batch can be cancelled, or the process can stop
before the writes commit. A failed multi-text request falls back to the
single-text request each store already makes.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from cpersona import embedding_prefill
from cpersona import session
from cpersona.utils import sanitize_content_with_flag

#: The most operations one request carries. Each computes an embedding when it
#: writes, so a request stays short enough to answer in one HTTP exchange; a
#: sender with more sends another request.
MAX_OPS = 100

#: Store calls previewed and embedded together. Eight bounds the speculative
#: exposure of one window once its multi-text request is in flight, while still
#: removing most of the fixed cost of one embedding request per store.
PREFILL_WINDOW = 8

#: Consecutive failed multi-text requests after which this batch stops asking for
#: them. One failure may be one text the backend refuses; two in a row is treated
#: as evidence that the backend cannot use the multi-text shape. The next batch
#: tries again, so a redeployed backend is not remembered as incapable forever.
PREFILL_FAILURE_LIMIT = 2

#: Operation -> (the tool it runs, the keys it takes besides ``op``, the ones it must carry).
OPERATIONS: dict[str, tuple[str, frozenset[str], frozenset[str]]] = {
    "add": ("store", frozenset({"id", "content", "timestamp", "metadata"}), frozenset({"content"})),
    "update": ("update_memory", frozenset({"memory_id", "content"}), frozenset({"memory_id", "content"})),
    "delete": ("delete_memory", frozenset({"memory_id"}), frozenset({"memory_id"})),
}

_REQUEST_KEYS = frozenset({"agent_id", "project_id", "channel", "dry_run", "ops"})


def _refused(why: str) -> tuple[int, dict]:
    return 400, {"ok": False, "error": f"{why}; nothing was run"}


def _calls(payload) -> tuple[list[tuple[str, dict]] | None, str]:
    """The tool calls a request asks for, or None and what is wrong with it."""
    if not isinstance(payload, dict):
        return None, "the request body must be a JSON object"
    strangers = sorted(set(payload) - _REQUEST_KEYS)
    if strangers:
        return None, f"the request does not take {', '.join(strangers)}"
    agent_id = payload.get("agent_id")
    if not isinstance(agent_id, str) or not agent_id:
        return None, "agent_id must name the agent the records belong to"
    scope = {}
    for key in ("project_id", "channel"):
        value = payload.get(key, "")
        if not isinstance(value, str):
            return None, f"{key} must be text"
        scope[key] = value
    if not isinstance(payload.get("dry_run", False), bool):
        return None, "dry_run must be true or false"
    ops = payload.get("ops")
    if not isinstance(ops, list) or not ops:
        return None, "ops must be a list of at least one operation"
    if len(ops) > MAX_OPS:
        return None, f"ops holds {len(ops)} operations and one request carries at most {MAX_OPS}"
    calls = []
    for index, op in enumerate(ops):
        name = op.get("op") if isinstance(op, dict) else None
        if not isinstance(name, str) or name not in OPERATIONS:
            return None, f"ops[{index}] must be an object whose op is one of {', '.join(OPERATIONS)}"
        tool, takes, needs = OPERATIONS[name]
        given = set(op) - {"op"}
        if given - takes:
            return None, f"ops[{index}] ({name}) does not take {', '.join(sorted(given - takes))}"
        if needs - given:
            return None, f"ops[{index}] ({name}) needs {', '.join(sorted(needs - given))}"
        arguments = {key: op[key] for key in given}
        # The agent is the request's, never an operation's: one batch writes one
        # agent's records. The bucket is where a store lands; an edit or a delete
        # names its row by id, and its tool takes no bucket.
        arguments["agent_id"] = agent_id
        if name == "add":
            arguments.update(scope)
        calls.append((tool, arguments))
    return calls, ""


async def _prefill_window(window, call, embedding_client) -> tuple[dict[str, object], bool | None]:
    """Vectors for the adds the write's own preview says would store.

    The preview is not a second set of write rules: each operation runs the same
    handler it is about to run, with ``session.PREVIEW`` stopping it where the
    write would start. In-batch duplicates cannot be found by that database
    probe because the earlier operations have not really written yet, so the
    sanitised texts and msg_ids seen in this window are tracked here as well.
    The tracking is deliberately conservative: a clash merely leaves a text out
    of the prefill, never changes what its operation answers.

    The second return value is whether the multi-text embedding request itself
    failed, or None when no such request was attempted. Any failure leaves an
    empty table: the real operations then make the single-text requests they
    always made, so prefill is a latency optimisation and never a new
    write-failure mode.
    """
    if len(window) < 2:
        return {}, None
    survivors: list[str] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    previewing = session.PREVIEW.set(True)
    try:
        for tool, arguments in window:
            try:
                content = sanitize_content_with_flag(arguments.get("content", ""))[0]
                msg_id = arguments.get("id") or ""
                clash = bool(msg_id and msg_id in seen_ids) or content in seen_texts
                if msg_id:
                    seen_ids.add(msg_id)
                seen_texts.add(content)
                if clash:
                    continue
                answer = await call(tool, arguments)
            except Exception:  # noqa: BLE001 - a text prefill cannot use stays with its own operation
                continue
            if answer.get("result") == "would_store":
                survivors.append(content)
    finally:
        session.PREVIEW.reset(previewing)
    if not survivors:
        return {}, None
    try:
        vectors = await embedding_client.embed(survivors)
    except Exception:  # noqa: BLE001 - fall back to the single request each store already makes
        return {}, True
    if not vectors or len(vectors) != len(survivors):
        return {}, True
    return dict(zip(survivors, vectors)), False


async def run(
    payload,
    *,
    refusal: Callable[[str, dict], str | None],
    call: Callable[[str, dict], Awaitable[dict]],
    embedding_client=None,
) -> tuple[int, dict]:
    """Answer one request: an HTTP status and the JSON body.

    ``refusal(tool, arguments)`` says why the tool's argument schema refuses the
    arguments, or None; ``call(tool, arguments)`` runs the tool's handler as the
    server holds it. Both are the server's, so this module decides nothing about
    a write that a tool call would not.

    ``embedding_client`` is passed only when the caller has already decided that
    these stores write local blobs. A request consisting entirely of adds then
    previews each eight-store window and embeds its survivors together. Anything
    else — a dry run, an update or delete, or no client — takes the unchanged
    one-operation-at-a-time path.
    """
    calls, wrong = _calls(payload)
    if calls is None:
        return _refused(wrong)
    for index, (tool, arguments) in enumerate(calls):
        why = refusal(tool, arguments)
        if why is not None:
            return _refused(f"ops[{index}] is not what {tool} takes: {why}")
    dry_run = payload.get("dry_run", False)

    async def run_calls(to_run):
        answers = []
        for tool, arguments in to_run:
            try:
                answers.append(await call(tool, arguments))
            except Exception as error:  # noqa: BLE001 - answered in the operation's place, as a tool call's is
                answers.append({"ok": False, "error": str(error)})
        return answers

    prefill = (
        not dry_run
        and embedding_client is not None
        and all(tool == "store" for tool, _ in calls)
    )
    if not prefill:
        previewing = session.PREVIEW.set(True) if dry_run else None
        try:
            results = await run_calls(calls)
        finally:
            if previewing is not None:
                session.PREVIEW.reset(previewing)
        return 200, {"ok": True, "dry_run": dry_run, "results": results}

    results = []
    prefill_failures = 0
    for start in range(0, len(calls), PREFILL_WINDOW):
        window = calls[start:start + PREFILL_WINDOW]
        table = {}
        if prefill_failures < PREFILL_FAILURE_LIMIT:
            table, failed = await _prefill_window(window, call, embedding_client)
            if failed is not None:
                prefill_failures = prefill_failures + 1 if failed else 0
        prefilled = embedding_prefill.PREFILLED.set(table)
        try:
            results.extend(await run_calls(window))
        finally:
            embedding_prefill.PREFILLED.reset(prefilled)
    return 200, {"ok": True, "dry_run": dry_run, "results": results}
