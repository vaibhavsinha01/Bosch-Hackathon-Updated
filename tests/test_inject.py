import random
import re
from datetime import datetime, timedelta

import polars as pl

from logpulse import inject as I
from logpulse import signals as S
from logpulse.parse import mask_expr


def _log(minutes: int = 10) -> list[str]:
    """A small executor log: a task, broadcast/Python timings every 30 s, a
    stack trace mid-way, and the normal goodbye at the end."""
    t0 = datetime(2017, 3, 28, 18, 0, 0)
    out = [f"{t0:%y/%m/%d %H:%M:%S} INFO executor.CoarseGrainedExecutorBackend: Successfully registered with driver"]
    for k in range(minutes * 2):
        t = t0 + timedelta(seconds=30 * (k + 1))
        s = f"{t:%y/%m/%d %H:%M:%S}"
        out += [f"{s} INFO executor.Executor: Running task {k}.0 in stage 1.0 (TID {k})",
                f"{s} INFO broadcast.TorrentBroadcast: Reading broadcast variable {k} took 10 ms",
                f"{s} INFO python.PythonRunner: Times: total = 200, boot = 5, init = 3, finish = 192"]
        if k == 7:
            out += [f"{s} WARN executor.Executor: Something odd", "java.io.IOException: odd", "\tat a.b(C.java:1)"]
    end = t0 + timedelta(minutes=minutes, seconds=40)
    out += [f"{end:%y/%m/%d %H:%M:%S} ERROR executor.CoarseGrainedExecutorBackend: RECEIVED SIGNAL 15: SIGTERM",
            f"{end:%y/%m/%d %H:%M:%S} INFO util.ShutdownHookManager: Shutdown hook called"]
    return out


def _sorted(lines: list[str]) -> bool:
    ts = [t for t in I.timestamps(lines) if t is not None]
    return ts == sorted(ts)


def test_insert_keeps_time_order_and_never_splits_a_trace():
    lines = _log()
    ts = I.timestamps(lines)
    trace_at = next(i for i, ln in enumerate(lines) if "Something odd" in ln)
    when = ts[trace_at]
    out = I.insert(lines, ts, [(when, [f"{when:%y/%m/%d %H:%M:%S} ERROR x.Y: planted"])])
    assert len(out) == len(lines) + 1
    k = out.index(next(ln for ln in out if "planted" in ln))
    assert out[k - 2:k] == ["java.io.IOException: odd", "\tat a.b(C.java:1)"]
    assert _sorted(out)


def test_silent_death_drops_the_goodbye():
    lines = _log()
    out, truth = I.silent_death(lines, random.Random(0), 0)
    assert len(out) < len(lines) * 0.6
    assert not any(I.GOODBYE.search(ln) for ln in out)
    assert truth["start"] == truth["end"] == max(t for t in I.timestamps(out) if t).isoformat()


def test_silent_death_needs_a_long_enough_log():
    assert I.silent_death(_log(minutes=3), random.Random(0), 0) is None


def test_latency_spike_multiplies_only_metric_numbers_inside_the_window():
    lines = _log()
    out, truth = I.latency_spike(lines, random.Random(0), 0)
    changed = [(a, b) for a, b in zip(lines, out) if a != b]
    assert len(changed) >= 3
    for a, b in changed:
        assert re.search(I.METRIC_RX, a)
        assert f"took {10 * I.LATENCY_FACTOR} ms" in b or f"total = {200 * I.LATENCY_FACTOR}," in b
        assert "ERROR" not in b and "WARN" not in b  # the anomaly is hidden in INFO lines
    lo, hi = datetime.fromisoformat(truth["start"]), datetime.fromisoformat(truth["end"])
    assert timedelta(minutes=2) <= hi - lo <= timedelta(minutes=4)  # spans >= 3 distinct minutes


def test_burst_and_flood_land_in_time_order_and_inside_their_window():
    lines = _log()
    for fn, n in ((I.novel_error_burst, 8), (I.rare_info_flood, 600)):
        out, truth = fn(lines, random.Random(1), 0)
        assert _sorted(out)
        new = [ln for ln in out if ln not in set(lines)]
        heads = [ln for ln in new if I.HEADER.match(ln)]
        assert len(heads) == n
        lo, hi = datetime.fromisoformat(truth["start"]), datetime.fromisoformat(truth["end"])
        assert all(lo <= t <= hi for t in I.timestamps(heads))


def _masked(texts: list[str]) -> list[str]:
    return pl.DataFrame({"content": texts}).select(mask_expr("content"))["content"].to_list()


def _novel_texts(fmt_list):
    return [msg.format(a=7, b=123) for msg in fmt_list]


def test_planted_novel_messages_are_unknown_to_every_rule():
    errors = _novel_texts(m for _, m, _ in I.NOVEL_ERRORS)
    floods = _novel_texts(m for _, m in I.FLOOD_INFO)
    known = {**S.FAILURE_SIGNALS, **S.LIFECYCLE_SIGNALS, **S.REDUNDANT_SIGNALS}
    for text in _masked(errors + floods):
        for name, rx in known.items():
            assert not re.search(rx, text), f"{text!r} matches {name}"
    for _, _, exc in I.NOVEL_ERRORS:
        for name, rx in S.STACK_SIGNALS.items():
            assert not re.search(rx, exc), f"{exc!r} matches {name}"
    # each instance is its own message, so it stays as rare as a real new failure
    assert len(set(_masked(errors))) == len(errors)
    assert len(set(_masked(floods))) == len(floods)


def test_known_task_oom_is_a_rule_family():
    out, truth = I.known_task_oom(_log(), random.Random(0), 0)
    line = next(ln for ln in out if "OutOfMemoryError" in ln or "Exception in task" in ln)
    content = line.split(": ", 1)[1]
    assert re.search(S.FAILURE_SIGNALS["task_fail"], _masked([content])[0])
