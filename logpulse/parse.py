"""Parser Agent: raw Spark log text -> structured events.

Steps
1. Split each line with a regex into timestamp, level, component and content.
2. Non-matching lines that look like a stack trace ("\tat ...", "Caused by",
   "java.io.IOException: ...", Python tracebacks) belong to the previous
   event: attach them as `stacktrace`. Other non-matching lines are
   application stdout (e.g. 5.5M "Update row: N" lines) or SLF4J preamble:
   they are counted per file and dropped.
3. Mask variable tokens (numbers, IPs, paths, ids) so that equal message
   shapes collapse to one string.
4. Run Drain3 only over the *unique* masked strings (orders of magnitude fewer
   than lines), giving every event a stable template id.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from logpulse.clean import clean_expr

HEADER_RE = r"^(\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}) ([A-Z]+) ([^\s:]+): ?(.*)$"
TS_FMT = "%y/%m/%d %H:%M:%S"
TRACE_RE = (
    r"^(\s+at |\s*\.\.\. \d+ more|Caused by:|Traceback \(|\s+File \"|"
    r"[\w$.]*(Exception|Error|Throwable)(:|$)|\s+\^|"
    # JVM thread crashes ("Exception in thread "main" ...") and the multi-line
    # YARN container diagnostics. Each is often the only record of a crash or
    # an exit code, so they must stay attached, never dropped as stdout.
    r"Exception in thread |Container exited with a non-zero exit code|Exit code: |"
    r"Container id: |Stack trace: |Killed by external signal|This token is expired|"
    r"Note: System times)"
)
MAX_TRACE_LINES = 25

# Applied in order; earlier, more specific patterns protect their tokens from
# the generic number mask at the end.
MASKS: list[tuple[str, str]] = [
    (r"hdfs://\S+", "<HDFS>"),
    (r"Paths:\S+", "Paths:<PATHS>"),  # variable-length file lists in one split
    (r"(?:akka\.tcp|spark|http|https)://\S+", "<URL>"),
    (r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", "<UUID>"),
    (r"\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?", "<IP>"),
    (r"(?:/[\w.\-]+){2,}/?", "<PATH>"),
    (r"0x[0-9a-fA-F]+", "<HEX>"),
    (r"@[0-9a-fA-F]{4,}\b", "@<HEX>"),
    (r"\bmesos-(?:slave|master)-\d+", "<HOST>"),
    (r"\b(?:rdd|broadcast|shuffle|taskresult|input|stream)_\d+(?:_\w+)?", "<BLOCK>"),
    (r"\d+(?:\.\d+)? ?(?:B|KB|MB|GB|TB)\b", "<SIZE>"),
    (r"-?\d+(?:\.\d+)?", "<NUM>"),
]


def read_lines(path: str | Path) -> pl.DataFrame:
    """Read a log file as one string column, keeping original line order."""
    df = pl.read_csv(
        path,
        has_header=False,
        separator="\x1f",
        quote_char=None,
        new_columns=["line"],
        encoding="utf8-lossy",
        infer_schema=False,
        truncate_ragged_lines=True,
    )
    return df.with_row_index("line_no", offset=1)


def mask_expr(col: str = "content") -> pl.Expr:
    expr = pl.col(col)
    for pattern, token in MASKS:
        expr = expr.str.replace_all(pattern, token)
    return expr.str.replace_all(r"\s+", " ").str.strip_chars()


def parse_lines(lines: pl.DataFrame, source: str = "") -> pl.DataFrame:
    """Turn a `line_no, line` frame into one row per log event."""
    df = lines.with_columns(pl.col("line").str.extract_groups(HEADER_RE).alias("h")).unnest("h")
    df = df.rename({"1": "ts_raw", "2": "level", "3": "component", "4": "content"})
    df = df.with_columns(pl.col("ts_raw").is_not_null().alias("is_header")).with_columns(
        pl.col("is_header").cum_sum().alias("event_idx")
    )

    heads = df.filter(pl.col("is_header"))
    conts = (
        df.filter(
            ~pl.col("is_header")
            & (pl.col("event_idx") > 0)
            & pl.col("line").str.contains(TRACE_RE)
        )
        .group_by("event_idx")
        .agg(
            pl.col("line").head(MAX_TRACE_LINES).str.join("\n").alias("stacktrace"),
            pl.len().alias("trace_lines"),
        )
    )
    events = (
        heads.join(conts, on="event_idx", how="left")
        .with_columns(
            pl.col("ts_raw").str.strptime(pl.Datetime("ms"), TS_FMT, strict=False).alias("ts"),
            pl.col("trace_lines").fill_null(0).cast(pl.Int32),
            pl.lit(source).alias("source"),
        )
        .with_columns(mask_expr("content").alias("masked"))
        .with_columns(clean_expr("masked").alias("clean_text"))
        .select(
            "source", "line_no", "ts", "level", "component", "content", "masked", "clean_text",
            "stacktrace", "trace_lines",
        )
        .sort("line_no")
    )
    return events


def parse_file(path: str | Path, source: str | None = None) -> pl.DataFrame:
    path = Path(path)
    return parse_lines(read_lines(path), source or str(path))


# ---------------------------------------------------------------- templates

def mine_templates(masked: list[str], keys: list[str], sim_th: float = 0.95) -> pl.DataFrame:
    """Drain3 over one representative per grouping key -> (masked, template_id, template).
    `keys[i]` is the grouping key of `masked[i]` (clean_text, or masked when cleaning is off)."""
    from drain3 import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig

    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = sim_th
    cfg.drain_depth = 4
    cfg.parametrize_numeric_tokens = True
    cfg.profiling_enabled = False
    tm = TemplateMiner(config=cfg)

    # Longest first gives Drain the richest examples before it generalises.
    reps: dict[str, str] = {}
    for m, k in sorted(zip(masked, keys), key=lambda x: (-len(x[0]), x[0])):
        reps.setdefault(k, m)
    key_cluster = {k: tm.add_log_message(m)["cluster_id"] for k, m in reps.items()}
    templates = {c.cluster_id: c.get_template() for c in tm.drain.clusters}
    cluster_of = {m: key_cluster[k] for m, k in zip(masked, keys)}
    # Renumber deterministically by first appearance in sorted order.
    rename: dict[int, str] = {}
    for m in sorted(cluster_of):
        cid = cluster_of[m]
        if cid not in rename:
            rename[cid] = f"T{len(rename) + 1:04d}"
    return pl.DataFrame(
        {
            "masked": list(cluster_of),
            "template_id": [rename[cluster_of[m]] for m in cluster_of],
            "template": [templates[cluster_of[m]] for m in cluster_of],
        }
    )


def grouping_accuracy(truth: list[str], pred: list[str]) -> float:
    """Loghub grouping accuracy: a line counts as correct when its predicted
    group contains exactly the same lines as its ground-truth group."""
    truth_groups: dict[str, set[int]] = {}
    pred_groups: dict[str, set[int]] = {}
    for i, (t, p) in enumerate(zip(truth, pred)):
        truth_groups.setdefault(t, set()).add(i)
        pred_groups.setdefault(p, set()).add(i)
    correct = sum(len(g) for g in pred_groups.values()
                  if g == truth_groups[truth[next(iter(g))]])
    return correct / max(len(truth), 1)
