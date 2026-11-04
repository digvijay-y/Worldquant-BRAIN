"""Small local lexical retrieval layer for papers and BRAIN documentation.

This is intentionally dependency-free. Exact experiment metrics remain in
JSON/Parquet/SQLite; retrieval is for qualitative context and citations.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    title: str
    text: str
    tokens: list[str]


def _clean(text: str, suffix: str) -> str:
    if suffix in {".html", ".htm"}:
        text = re.sub(r"(?is)<(script|style|svg).*?</\1>", " ", text)
        text = re.sub(r"(?is)<[^>]+>", " ", text)
        text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]{3,}", text.lower())


def build_index(paths: list[str | Path], *, chunk_words: int = 350) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for path_value in paths:
        path = Path(path_value)
        text = _clean(path.read_text(encoding="utf-8", errors="replace"), path.suffix.lower())
        words = text.split()
        title = path.stem
        for start in range(0, len(words), chunk_words):
            chunk_text = " ".join(words[start : start + chunk_words]).strip()
            if not chunk_text:
                continue
            chunk_id = f"{path.name}:{start // chunk_words + 1}"
            chunks.append(DocumentChunk(chunk_id, str(path), title, chunk_text, _tokens(chunk_text)))
    return chunks


def save_index(index: list[DocumentChunk], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps([asdict(chunk) for chunk in index], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_index(path: str | Path) -> list[DocumentChunk]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [DocumentChunk(**item) for item in payload]


def search(index: list[DocumentChunk], query: str, *, top_k: int = 5) -> list[DocumentChunk]:
    query_tokens = set(_tokens(query))
    scored: list[tuple[float, DocumentChunk]] = []
    for chunk in index:
        chunk_tokens = set(chunk.tokens)
        overlap = len(query_tokens & chunk_tokens)
        title_bonus = sum(1 for token in query_tokens if token in _tokens(chunk.title))
        if overlap:
            scored.append((overlap + title_bonus * 2, chunk))
    scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
    return [chunk for _, chunk in scored[:top_k]]
