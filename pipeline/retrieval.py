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


def retrieve_reference_context(
    query: str,
    *,
    roots: tuple[str | Path, ...] = ("docs", "research/papers"),
    exclude_path: str | Path | None = None,
    top_k: int = 6,
) -> list[DocumentChunk]:
    """Retrieve local research and BRAIN guidance, excluding the input paper."""

    excluded = Path(exclude_path).resolve() if exclude_path else None
    paths: list[Path] = []
    for root_value in roots:
        root = Path(root_value)
        if not root.exists():
            continue
        paths.extend(
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".html", ".htm", ".md", ".markdown", ".txt"}
            and (excluded is None or path.resolve() != excluded)
            and "_files" not in path.parts
        )
    return search(build_index(sorted(set(paths))), query, top_k=top_k)


def retrieve_experiment_context(
    query: str,
    *,
    cache_path: str | Path = "research/candidate_cache.json",
    top_k: int = 5,
) -> list[DocumentChunk]:
    """Retrieve prior training-split outcomes as qualitative search memory.

    Holdout/test metrics are deliberately excluded so they cannot steer
    candidate generation.
    """

    path = Path(cache_path)
    if not path.exists():
        return []
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    chunks: list[DocumentChunk] = []
    for alpha_hash, record in records.items():
        evaluation = record.get("evaluation") or {}
        metrics = evaluation.get("metrics") or {}
        if metrics.get("selection_split") != "train":
            continue
        payload = record.get("payload") or {}
        expression = payload.get("regular", "")
        settings = payload.get("settings", {})
        summary = (
            f"Prior BRAIN experiment {record.get('candidate_id', alpha_hash)}; "
            f"status={evaluation.get('status', record.get('status', 'unknown'))}; "
            f"region={settings.get('region', '')}; universe={settings.get('universe', '')}; "
            f"language={settings.get('language', '')}; "
            f"training Sharpe={metrics.get('sharpe')}; training fitness={metrics.get('fitness')}; "
            f"training turnover={metrics.get('turnover')}; expression={expression}"
        )
        chunks.append(
            DocumentChunk(
                chunk_id=f"experiment:{alpha_hash[:12]}",
                source=str(path),
                title="Prior training-split Alpha experiment",
                text=summary,
                tokens=_tokens(summary),
            )
        )
    return search(chunks, query, top_k=top_k)
