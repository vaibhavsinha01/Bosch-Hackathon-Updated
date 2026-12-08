"""Cleaning for grouping: turns a masked message into `clean_text`.

Runs at ingest, right after masking, as one polars expression (fast on every line).
`content`, `masked`, signals and evidence are never changed. Only `clean_text`
decides which messages share a template. Set LOGPULSE_CLEAN=0 to group on `masked`.
"""
from __future__ import annotations

import os

import polars as pl

STOPWORDS = r"\b(?:a|an|and|are|as|at|be|by|for|from|in|into|is|it|of|on|or|the|to|with|was|were|been)\b"


def enabled() -> bool:
    return os.environ.get("LOGPULSE_CLEAN", "1") != "0"


def clean_expr(col: str = "masked") -> pl.Expr:
    return (
        pl.col(col)
        .str.replace_all(r"<[A-Za-z_]+>", " placeholder ")      # 1. placeholders -> one word
        .str.to_lowercase()                                      # 2. lowercase
        .str.replace_all(r"[^a-z0-9\s]", " ")                    # 4. commas and symbols
        .str.replace_all(STOPWORDS, " ")                         # 5. stopwords
        .str.replace_all(r"\b(\w{3,}?)(?:ing|ed)\b", "$1")       # 3. stemming: -ing, -ed
        .str.replace_all(r"\b(\w{3,}[^s])s\b", "$1")             #    plural -s
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )
