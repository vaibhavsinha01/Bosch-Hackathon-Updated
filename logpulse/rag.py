"""Retrieval over the Spark/YARN error knowledge base (data/rag_data/rag_data.txt).

The file is split into chunks at each "### CHUNK <id> | <title>" heading. Chunks are
ranked with TF-IDF cosine similarity in plain Python, so there are no extra dependencies.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

KB_PATH = Path(__file__).resolve().parents[1] / "data" / "rag_data" / "rag_data.txt"
_HEADING = re.compile(r"^### CHUNK ", re.M)
_WORD = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    "a an and are as at be by for from how in into is it of on or the to what when which why with "
    "this that these those do does not no can should use".split()
)


def load_chunks(path: Path = KB_PATH) -> list[str]:
    """Return one string per chunk, starting with its '### CHUNK' heading."""
    text = path.read_text(encoding="utf-8")
    return [("### CHUNK " + part).strip() for part in _HEADING.split(text)[1:]]


def _tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1]


@lru_cache(maxsize=1)
def _index() -> tuple[list[str], list[Counter], dict[str, float]]:
    chunks = load_chunks()
    docs = [Counter(_tokens(c)) for c in chunks]
    df = Counter(term for d in docs for term in d)
    n = len(docs)
    idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
    return chunks, docs, idf


def _weights(counts: Counter, idf: dict[str, float]) -> dict[str, float]:
    w = {t: (1 + math.log(c)) * idf[t] for t, c in counts.items() if t in idf}
    norm = math.sqrt(sum(v * v for v in w.values())) or 1.0
    return {t: v / norm for t, v in w.items()}


def search(query: str, k: int = 3) -> list[str]:
    """Return the k chunks most similar to the query (empty if no word overlaps)."""
    chunks, docs, idf = _index()
    q = _weights(Counter(_tokens(query)), idf)
    scored = []
    for i, d in enumerate(docs):
        dw = _weights(d, idf)
        score = sum(v * dw.get(t, 0.0) for t, v in q.items())
        if score > 0:
            scored.append((score, i))
    scored.sort(reverse=True)
    return [chunks[i] for _, i in scored[:k]]
