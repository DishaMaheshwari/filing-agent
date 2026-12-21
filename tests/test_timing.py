"""Per-stage timing helper."""
import time

import pytest

from filing_agent.timing import stage


def test_records_milliseconds_spent_in_the_block():
    timings = {}
    with stage(timings, "work"):
        time.sleep(0.02)
    assert 15 <= timings["work"] < 500


def test_a_stage_that_runs_twice_accumulates():
    timings = {}
    for _ in range(2):
        with stage(timings, "work"):
            time.sleep(0.01)
    assert timings["work"] >= 15


def test_none_is_a_no_op():
    with stage(None, "work"):
        pass   # must not raise


def test_time_is_recorded_even_when_the_block_raises():
    timings = {}
    with pytest.raises(RuntimeError):
        with stage(timings, "boom"):
            raise RuntimeError("fail")
    assert "boom" in timings
