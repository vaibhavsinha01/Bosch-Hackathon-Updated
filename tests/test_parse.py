from pathlib import Path

import polars as pl
import pytest

from logpulse.parse import grouping_accuracy, mine_templates, parse_file, parse_lines

SAMPLE = Path("data/sample/Spark_2k.log")


def _lines(text: str) -> pl.DataFrame:
    return pl.DataFrame({"line": text.strip("\n").split("\n")}).with_row_index("line_no", offset=1)


def test_header_split():
    ev = parse_lines(_lines("17/06/09 20:10:40 INFO executor.Executor: Running task 0.0 in stage 1.0 (TID 8)"))
    row = ev.row(0, named=True)
    assert row["level"] == "INFO"
    assert row["component"] == "executor.Executor"
    assert row["content"] == "Running task 0.0 in stage 1.0 (TID 8)"
    assert str(row["ts"]) == "2017-06-09 20:10:40"


def test_stacktrace_attached_to_previous_event():
    text = """17/06/09 20:10:40 ERROR executor.Executor: Exception in task 1.0 in stage 2.0 (TID 9)
java.lang.OutOfMemoryError: Java heap space
\tat org.apache.spark.Foo.bar(Foo.scala:10)
17/06/09 20:10:41 INFO executor.Executor: Running task 2.0 in stage 2.0 (TID 10)"""
    ev = parse_lines(_lines(text))
    assert ev.height == 2
    first = ev.row(0, named=True)
    assert first["trace_lines"] == 2
    assert "OutOfMemoryError" in first["stacktrace"]
    assert ev.row(1, named=True)["trace_lines"] == 0


def test_stdout_and_slf4j_lines_are_dropped_not_attached():
    text = """SLF4J: Class path contains multiple SLF4J bindings.
17/04/13 20:01:58 INFO storage.MemoryStore: Block broadcast_2 stored as values in memory (estimated size 9.3 KB, free 2.6 GB)
Update row: 31457
Update row: 31458
17/04/13 20:02:00 ERROR shuffle.RetryingBlockFetcher: Exception while beginning fetch of 1 outstanding blocks
java.io.IOException: Failed to connect to mesos-slave-08/10.10.34.18:40363
\tat org.apache.spark.network.client.TransportClientFactory.createClient(TransportClientFactory.java:193)
\t... 3 more
Caused by: java.net.ConnectException: Connection refused"""
    ev = parse_lines(_lines(text))
    assert ev.height == 2
    assert ev["trace_lines"].to_list() == [0, 4]
    assert "Connection refused" in ev.row(1, named=True)["stacktrace"]
    assert ev.row(0, named=True)["masked"] == (
        "Block <BLOCK> stored as values in memory (estimated size <SIZE>, free <SIZE>)"
    )


def test_crash_and_container_diagnostics_are_kept():
    """These lines were once dropped as stdout; each is the only record of a
    JVM crash or a container exit code, so they must be attached."""
    text = """17/05/02 15:12:22 INFO spark.SecurityManager: SecurityManager: authentication disabled
Exception in thread "main" java.lang.reflect.UndeclaredThrowableException
17/04/20 15:00:15 WARN YarnAllocator: Container marked as failed: container_1_0072_02_000005 on host: mesos-master-2. Exit status: 143. Diagnostics: Container killed on request. Exit code is 143
Container exited with a non-zero exit code 143
Killed by external signal
Update row: 7"""
    ev = parse_lines(_lines(text))
    assert ev.height == 2
    assert ev["trace_lines"].to_list() == [1, 2]
    assert 'Exception in thread "main"' in ev.row(0, named=True)["stacktrace"]
    assert "non-zero exit code 143" in ev.row(1, named=True)["stacktrace"]


def test_masking_collapses_variable_tokens():
    text = """17/06/09 20:10:40 INFO storage.BlockManager: Found block rdd_2_0 locally
17/06/09 20:10:41 INFO storage.BlockManager: Found block rdd_17_33 locally
17/06/09 20:10:42 INFO rdd.HadoopRDD: Input split: hdfs://10.10.34.11:9000/pjhe/test/1/part-00001:0+1342"""
    ev = parse_lines(_lines(text))
    m = ev["masked"].to_list()
    assert m[0] == m[1] == "Found block <BLOCK> locally"
    assert m[2] == "Input split: <HDFS>"


@pytest.mark.skipif(not SAMPLE.exists(), reason="2k sample not present")
def test_grouping_accuracy_on_spark_2k():
    ev = parse_file(SAMPLE)
    assert ev.height == 2000
    u = ev.select("masked", "clean_text").unique("masked")
    tmpl = mine_templates(u["masked"].to_list(), u["clean_text"].to_list())
    ev = ev.join(tmpl, on="masked", how="left")
    truth = pl.read_csv("data/sample/Spark_2k.log_structured.csv")["EventId"].to_list()
    ga = grouping_accuracy(truth, ev["template_id"].to_list())
    print(f"grouping accuracy={ga:.3f}, templates={tmpl['template_id'].n_unique()}")
    assert ga >= 0.95


def test_grouping_accuracy_metric():
    assert grouping_accuracy(["a", "a", "b"], ["x", "x", "y"]) == 1.0
    assert grouping_accuracy(["a", "a", "b"], ["x", "x", "x"]) == 0.0
    assert grouping_accuracy(["a", "a", "b"], ["x", "y", "z"]) == pytest.approx(1 / 3)
