from datetime import datetime, timedelta

import polars as pl
import pytest

from logpulse import config as C
from logpulse.detect import sequence, silence

T0 = datetime(2017, 4, 1, 12, 0)
SCORES = C.PROC / "scores.parquet"


def _win(app, cid, minute, n=5, bye=0, driver=False, attempt=1):
    return {"app_id": app, "container_id": cid, "window": T0 + timedelta(minutes=minute), "n_events": n,
            "n_driver_exit": bye, "n_shutdown": 0, "is_driver": driver, "attempt": attempt}


def test_silent_exit_only_for_executors_that_vanish_while_the_attempt_runs_on():
    rows = [
        # driver runs minutes 0-10
        *[_win("a", "drv", m, driver=True) for m in range(11)],
        # e_bye: ends at minute 3 with a goodbye -> normal
        _win("a", "e_bye", 2), _win("a", "e_bye", 3, bye=1),
        # e_lost: ends at minute 4 without a goodbye, app runs 6 more minutes -> silent exit
        _win("a", "e_lost", 3), _win("a", "e_lost", 4),
        # e_late: no goodbye but its log ends 1 minute before the attempt -> inside grace, not flagged
        _win("a", "e_late", 8), _win("a", "e_late", 9),
    ]
    hits = silence.silent_exits(pl.DataFrame(rows))
    assert hits["container_id"].to_list() == ["e_lost"]
    assert hits["window"][0] == T0 + timedelta(minutes=4)
    assert hits["gap_min"][0] == 6


def test_driver_end_is_never_a_silent_exit():
    rows = [_win("a", "drv", m, driver=True) for m in range(3)] + [_win("a", "e", m) for m in range(10)]
    assert silence.silent_exits(pl.DataFrame(rows)).height == 0


def test_rare_transition_is_flagged_only_with_enough_support(tmp_path):
    # A -> B 20,000 times, then a single A -> C: P(C|A) = 1/20,001 < 1e-4, support 20,001.
    tids = ["A", "B"] * 20_000 + ["A", "C"]
    n = len(tids)
    ev = pl.DataFrame({
        "app_id": ["x"] * n, "container_id": ["c1"] * n, "line_no": list(range(n)),
        "ts": [T0 + timedelta(seconds=i // 100) for i in range(n)], "template_id": tids,
    })
    path = tmp_path / "ev.parquet"
    ev.write_parquet(path)
    w = sequence.window_scores(path)
    flagged = w.filter(pl.col("n_rare_trans") > 0)
    assert flagged.height == 1
    assert flagged["seq_example"][0] == "A -> C"
    assert flagged["window"][0] == ev["ts"][-1].replace(second=0)


@pytest.mark.skipif(not SCORES.exists(), reason="needs the pipeline outputs")
def test_ensemble_decision_rule_holds_on_real_scores():
    s = pl.read_parquet(SCORES)
    votes = s["stat_hit"].cast(pl.Int32) + s["if_hit"].cast(pl.Int32) + s["seq_hit"].cast(pl.Int32)
    expected = s["rule_hit"] | s["silence_hit"] | (votes >= 2) | (s["stat_persist"] >= 2)
    assert (s["is_anomaly"] == expected).all()
    # a lone L3 or L4 hit never alerts
    lone = s.filter((votes == 1) & ~pl.col("stat_hit") & ~pl.col("rule_hit") & ~pl.col("silence_hit"))
    assert not lone["is_anomaly"].any()
    # a silence-only alert cannot be raised before the grace period ends
    only = s.filter(pl.col("silence_hit") & ~pl.col("rule_hit") & (votes < 2) & (pl.col("stat_persist") < 2))
    assert (only["alert_at"] == only["window"] + timedelta(minutes=1 + silence.GRACE_MIN)).all()
