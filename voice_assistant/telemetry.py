"""Optional bounded lifecycle events shared by the host and evaluation runner."""

import time


def emit(observer, event, **fields):
    if observer is not None:
        observer({"event": event, "at": time.perf_counter(), **fields})
