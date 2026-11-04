"""Paper ingestion and conservative first-pass extraction.

This module intentionally does not claim to perform full scientific extraction.
It creates a traceable draft that a later LLM extraction stage can refine.
"""

from __future__ import annotations

import hashlib
import html
import re
from pathlib import Path

from .schemas import Hypothesis, PaperRecord, Provenance


SUPPORTED_TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".html", ".htm"}


def _clean_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style|svg).*?</\1>", " ", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def read_source(path: str | Path) -> str:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in SUPPORTED_TEXT_SUFFIXES:
        text = source.read_text(encoding="utf-8", errors="replace")
        return _clean_html(text) if suffix in {".html", ".htm"} else text.replace("\r\n", "\n").strip()

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "PDF input requires pypdf. Install project requirements before using PDF ingestion."
            ) from exc
        reader = PdfReader(str(source))
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()

    raise ValueError(f"Unsupported paper type: {source.suffix}. Use PDF, HTML, Markdown, or text.")


def _paper_id(path: Path, text: str) -> str:
    digest = hashlib.sha256((str(path.resolve()) + "\0" + text).encode("utf-8")).hexdigest()
    return f"paper_{digest[:16]}"


def _title(path: Path, text: str) -> str:
    heading = re.search(r"(?m)^\s{0,3}#\s+(.+?)\s*$", text)
    if heading:
        return heading.group(1).strip()
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first_line[:160] or path.stem


def _candidate_sentences(text: str) -> list[str]:
    patterns = re.compile(
        r"(?i)\b(find|show|demonstrate|predict|forecast|earnings|return|momentum|reversal|value|quality|volatility)\b"
    )
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [sentence.strip() for sentence in sentences if patterns.search(sentence)][:8]


def extract_paper(path: str | Path) -> PaperRecord:
    source = Path(path)
    text = read_source(source)
    paper_id = _paper_id(source, text)
    sentences = _candidate_sentences(text)
    hypotheses = [
        Hypothesis(
            hypothesis_id=f"{paper_id}_h{i:03d}",
            statement=sentence,
            provenance=[Provenance(source=str(source), locator="heuristic sentence extraction", excerpt=sentence)],
        )
        for i, sentence in enumerate(sentences, start=1)
    ]
    return PaperRecord(
        paper_id=paper_id,
        title=_title(source, text),
        source_path=str(source),
        abstract=text[:1200],
        hypotheses=hypotheses,
        provenance=[Provenance(source=str(source), locator="full document")],
    )
