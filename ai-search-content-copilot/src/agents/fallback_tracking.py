"""Optional diagnostics for local-business pipeline runs."""
from contextlib import contextmanager
from contextvars import ContextVar

_events = ContextVar("local_agent_fallbacks", default=None)


@contextmanager
def capture_fallbacks():
    events = []
    token = _events.set(events)
    try:
        yield events
    finally:
        _events.reset(token)


def record_fallback(agent, error):
    events = _events.get()
    if events is not None:
        events.append({"agent": agent, "error_kind": type(error).__name__, "error": str(error)[:500]})
