import polars as pl
import pytest

from logpulse import config as C
from logpulse.filter import app_manifest, droppable_expr

HAVE_DATA = C.FULL_EVENTS.exists() and C.FILTERED_EVENTS.exists() and C.APPS_MANIFEST.exists()


def test_never_drops_warn_error_or_stacktrace_rows():
    df = pl.DataFrame({
        "template_id": ["T1", "T1", "T1", "T2"],
        "level": ["INFO", "WARN", "INFO", "INFO"],
        "trace_lines": [0, 0, 3, 0],
    })
    dropped = df.filter(droppable_expr(["T1"]))
    assert dropped.height == 1  # only the plain INFO row of a redundant template
    assert dropped.row(0, named=True) == {"template_id": "T1", "level": "INFO", "trace_lines": 0}


def _events(apps: dict[str, dict]) -> pl.LazyFrame:
    rows = []
    for app, spec in apps.items():
        for i in range(spec["n"]):
            rows.append({"app_id": app, "template_id": spec.get("tid", "OK"),
                         "attempt": spec.get("attempt", 1), "stacktrace": None})
    return pl.DataFrame(rows, schema_overrides={"stacktrace": pl.Utf8}).lazy()


def test_manifest_keeps_every_failing_app_and_samples_clean_ones():
    apps = {f"clean_{i}": {"n": 5} for i in range(8)}
    apps["fail_rule"] = {"n": 5, "tid": "BAD"}
    apps["fail_retry"] = {"n": 5, "attempt": 2}
    m = app_manifest(_events(apps), clean_fraction=0.25, seed=7, all_apps=False, fail_ids=["BAD"])
    kept = set(m.filter("kept")["app_id"])
    assert {"fail_rule", "fail_retry"} <= kept
    clean = m.filter(~pl.col("failure_evidence"))
    assert clean["kept"].sum() == 2  # 25% of 8
    assert clean["weight"].unique().to_list() == [4.0]  # each kept clean app stands for 4
    assert m.filter(pl.col("failure_evidence"))["weight"].unique().to_list() == [1.0]


def test_manifest_is_deterministic_and_keeps_one_per_band():
    apps = {f"clean_{i}": {"n": 5} for i in range(3)}
    a = app_manifest(_events(apps), 0.01, seed=7, all_apps=False, fail_ids=[])
    b = app_manifest(_events(apps), 0.01, seed=7, all_apps=False, fail_ids=[])
    assert a.equals(b)
    assert a["kept"].sum() == 1  # min 1 per size band, even at 1%


def test_all_apps_keeps_everything():
    apps = {f"clean_{i}": {"n": 5} for i in range(4)}
    m = app_manifest(_events(apps), 0.25, seed=7, all_apps=True, fail_ids=[])
    assert m["kept"].all() and m["weight"].unique().to_list() == [1.0]


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/processed from the pipeline")
def test_filtered_features_equal_full_features_for_kept_apps():
    """The row cut is lossless for every feature: dropped rows come back as counts."""
    from logpulse import features as F

    kept = pl.read_parquet(C.APPS_MANIFEST).filter("kept")["app_id"]
    full = F.build(C.FULL_EVENTS, dropped_path=None).filter(pl.col("app_id").is_in(kept.implode()))
    filt = F.build(C.FILTERED_EVENTS)
    keys = ["app_id", "container_id", "window"]
    assert full.shape == filt.shape
    assert full.sort(keys).equals(filt.select(full.columns).sort(keys))


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/processed from the pipeline")
def test_filtered_keeps_every_warn_error_row_of_kept_apps():
    kept = pl.read_parquet(C.APPS_MANIFEST).filter("kept")["app_id"].implode()
    we = pl.col("level").is_in(["WARN", "ERROR"])
    n_full = pl.scan_parquet(C.FULL_EVENTS).filter(pl.col("app_id").is_in(kept) & we).select(pl.len()).collect().item()
    n_filt = pl.scan_parquet(C.FILTERED_EVENTS).filter(we).select(pl.len()).collect().item()
    assert n_full == n_filt > 0

