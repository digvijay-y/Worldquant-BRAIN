"""Curate supervised Alpha examples from verified, evaluated research only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def curated_examples(research_root: str | Path) -> list[dict[str, Any]]:
    """Return prompt/completion pairs; never include raw API or account records."""
    root = Path(research_root)
    records: dict[str, dict[str, Any]] = {}
    for path in sorted((root / "inbox").glob("*/candidates.json")) + [root / "candidate_cache.json"]:
        if path.exists():
            records.update(json.loads(path.read_text(encoding="utf-8")))

    context: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted((root / "inbox").glob("*/dry_run.json")):
        job = json.loads(path.read_text(encoding="utf-8"))
        paper = job.get("paper") or {}
        mappings = {item.get("hypothesis_id"): item for item in job.get("mappings", [])}
        for hypothesis in paper.get("hypotheses", []):
            hypothesis_id = hypothesis.get("hypothesis_id")
            mapping = mappings.get(hypothesis_id) or {}
            context[(paper.get("paper_id", ""), hypothesis_id)] = {
                "thesis": hypothesis.get("statement", ""),
                "mechanism": hypothesis.get("mechanism", ""),
                "holding_horizon": hypothesis.get("holding_horizon", ""),
                "verified_fields": [item["resolved"] for item in mapping.get("fields", [])
                                    if item.get("status") == "verified" and item.get("resolved")],
                "verified_operators": [item["resolved"] for item in mapping.get("operators", [])
                                       if item.get("status") == "verified" and item.get("resolved")],
            }

    examples = []
    for record in records.values():
        evaluation = record.get("evaluation") or {}
        metrics = evaluation.get("metrics") or {}
        payload = record.get("payload") or {}
        settings = payload.get("settings") or {}
        expression = payload.get("regular")
        if (evaluation.get("status") != "passed" or metrics.get("selection_split") != "train"
                or not record.get("alpha_id") or settings.get("language") != "FASTEXPR"
                or not isinstance(expression, str) or not expression.strip()):
            continue
        paper_id = str(record.get("paper_id") or "")
        if not paper_id:
            continue
        hypothesis_context = context.get((paper_id, record.get("hypothesis_id")))
        if not hypothesis_context or not hypothesis_context["thesis"]:
            continue
        # Keep the complete settings so the model cannot learn an expression
        # divorced from the universe, delay, and neutralization where it worked.
        prompt = {
            "task": "Propose one BRAIN Fast Expression candidate for review. Use verified fields only.",
            "paper_id": paper_id,
            "hypothesis_id": record.get("hypothesis_id", ""),
            "category": record.get("category", "unclassified"),
            "settings": settings,
            **hypothesis_context,
        }
        completion = {"expression": expression}
        examples.append({
            "paper_id": paper_id,
            "messages": [
                {"role": "user", "content": json.dumps(prompt, sort_keys=True)},
                {"role": "assistant", "content": json.dumps(completion, sort_keys=True)},
            ],
        })
    return examples


def export_splits(research_root: str | Path, output_dir: str | Path) -> dict[str, int]:
    """Split by paper to prevent near-identical variants crossing validation."""
    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for example in curated_examples(research_root):
        digest = hashlib.sha256(example["paper_id"].encode()).digest()
        split = "validation" if digest[0] < 51 else "train"
        buckets[split].append({"messages": example["messages"]})
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for split, rows in buckets.items():
        (destination / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
    return {key: len(rows) for key, rows in buckets.items()}
