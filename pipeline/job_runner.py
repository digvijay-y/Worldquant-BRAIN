"""Process an attachment job through extraction and dry-run planning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .brain_registry import BrainRegistry
from .candidates import generate_candidates
from .dedup import CandidateCache
from .extract_paper import _paper_id, read_source
from .map_to_brain import map_hypothesis
from .matrix import expand_candidates
from .providers import provider_from_environment
from .python_alphas import generate_python_candidates
from .scheduler import SimulationBudget, plan_simulations
from .structured_extract import build_extraction_prompt, parse_structured_json
from .validation import validate_candidates


def process_job(
    manifest_path: str | Path,
    *,
    registry: BrainRegistry,
    structured_response_path: str | Path | None = None,
    provider_api_key: str | None = None,
) -> dict[str, Any]:
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    paper_path = Path(manifest["attachment"])
    text = read_source(paper_path)
    paper_id = _paper_id(paper_path, text)

    if structured_response_path:
        raw = Path(structured_response_path).read_text(encoding="utf-8")
    else:
        provider = provider_from_environment(
            manifest.get("provider", "openai"),
            manifest.get("model"),
            api_key=provider_api_key,
        )
        raw = provider.generate(build_extraction_prompt(text, paper_path))
    paper = parse_structured_json(raw, paper_id=paper_id, source_path=str(paper_path))

    regions = manifest.get("regions") or ["USA"]
    universes = manifest.get("universes") or ["TOP3000"]
    delays = manifest.get("delays") or [1]
    neutralizations = manifest.get("neutralizations") or ["SUBINDUSTRY"]
    mappings = []
    base_candidates = []
    python_candidates = []
    for hypothesis in paper.hypotheses:
        mapping = map_hypothesis(paper.paper_id, hypothesis, registry)
        mappings.append(mapping)
        base_candidates.extend(
            generate_candidates(
                paper.paper_id,
                hypothesis,
                mapping,
                region=regions[0],
                universe=universes[0],
                delay=delays[0],
            )
        )
        python_candidates.extend(
            generate_python_candidates(
                paper.paper_id,
                hypothesis,
                region=regions[0],
                universe=universes[0],
                delay=delays[0],
                neutralization=neutralizations[0],
            )
        )
    candidates = expand_candidates(
        base_candidates + python_candidates,
        regions=regions,
        universes=universes,
        delays=delays,
        neutralizations=neutralizations,
    )
    valid_candidates, validation = validate_candidates(candidates)
    cache = CandidateCache(manifest_file.parent / "candidates.json")
    planned = plan_simulations(
        valid_candidates,
        budget=SimulationBudget(max_submissions=int(manifest.get("budget", 50))),
        known_hashes=set(cache.records),
    )
    output = {
        "job_id": manifest["job_id"],
        "paper": paper.to_dict(),
        "mappings": [item.to_dict() for item in mappings],
        "candidates": [item.to_dict() for item in valid_candidates],
        "fast_expression_candidates": [item.to_dict() for item in valid_candidates if item.language == "FASTEXPR"],
        "python_alpha_candidates": [item.to_dict() for item in valid_candidates if item.language == "PYTHON"],
        "validation": [item.__dict__ for item in validation],
        "simulation_plan": [item.__dict__ for item in planned],
        "status": "dry_run_ready",
    }
    result_path = manifest_file.parent / "dry_run.json"
    result_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest["status"] = "dry_run_ready"
    manifest["result"] = str(result_path)
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output
