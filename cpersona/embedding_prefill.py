"""Request-scoped embedding prefill for the batch write route.

The batch route previews a small window of store calls, embeds the survivors in
one request, and puts the vectors here while that window runs for real. The
table is a ContextVar because the local service can answer several batches at
once: one request's table must never be visible to another request, and it must
not outlive the window that filled it.
"""

from contextvars import ContextVar

#: Sanitised content -> the vector the batch request returned for it. None outside
#: the real execution of one prefilled window.
PREFILLED: ContextVar[dict[str, object] | None] = ContextVar("cpersona_embedding_prefill", default=None)


def lookup(text: str):
    """The vector prefill carries for exactly this sanitised text, or None."""
    table = PREFILLED.get()
    return None if table is None else table.get(text)
