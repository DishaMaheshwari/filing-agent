"""Per-stage timing. Pass a dict as `timings` and each timed stage adds its milliseconds to it."""
import time
from contextlib import contextmanager


@contextmanager
def stage(timings: dict | None, name: str):
    """Add the milliseconds spent inside the block to timings[name].

    Does nothing when `timings` is None, so production calls pay no cost. The time is
    recorded even if the block raises, and a stage that runs twice accumulates.
    """
    if timings is None:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = timings.get(name, 0.0) + (time.perf_counter() - start) * 1000
