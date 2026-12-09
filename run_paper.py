"""Submit one paper to a configured extraction provider, then dry-run BRAIN research.

Examples:
    python run_paper.py paper.pdf --provider openai --output research/run.json
    python run_paper.py paper.pdf --provider mistral --model mistral-large-latest

The command never submits BRAIN simulations. It produces structured extraction,
verified mappings, candidates, and a bounded simulation plan.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.candidates import generate_candidates
from pipeline.dedup import CandidateCache
from pipeline.extract_paper import read_source, _paper_id
from pipeline.map_to_brain import load_default_registry, map_hypothesis
from pipeline.matrix import expand_candidates
from pipeline.orchestrator import DryRunBundle
from pipeline.providers import provider_from_environment
from pipeline.python_alphas import generate_python_candidates
from pipeline.scheduler import SimulationBudget, plan_simulations
from pipeline.slm_candidates import propose_candidate
from pipeline.structured_extract import build_extraction_prompt, parse_structured_json
from pipeline.validation import validate_candidates


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a paper through provider extraction and BRAIN dry-run planning.")
    parser.add_argument("paper", type=Path, help="Paper path supplied by the chat attachment or local filesystem")
    parser.add_argument("--provider", choices=["openai", "mistral", "ollama"], required=True)
    parser.add_argument("--model")
    parser.add_argument("--slm-proposal", action="store_true", help="Ask a local Ollama model for one guarded expression per hypothesis")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("research/experiment_cache/candidates.json"))
    parser.add_argument("--region", help="Backward-compatible single-region option")
    parser.add_argument("--regions", nargs="+", help="Regions to test")
    parser.add_argument("--universe", default="TOP3000")
    parser.add_argument("--universes", nargs="+", help="Universes to test")
    parser.add_argument("--delay", type=int, default=1)
    parser.add_argument("--delays", nargs="+", type=int, help="Delays to test")
    parser.add_argument("--neutralizations", nargs="+", default=["SUBINDUSTRY"])
    parser.add_argument("--budget", type=int, default=50)
    args = parser.parse_args()
    if args.slm_proposal and args.provider != "ollama":
        parser.error("--slm-proposal requires --provider ollama")

    text = read_source(args.paper)
    paper_id = _paper_id(args.paper, text)
    provider = provider_from_environment(args.provider, args.model)
    paper = parse_structured_json(
        provider.generate(build_extraction_prompt(text, args.paper)),
        paper_id=paper_id,
        source_path=str(args.paper),
    )

    regions = args.regions or [args.region or "USA"]
    universes = args.universes or [args.universe]
    delays = args.delays or [args.delay]
    registry = load_default_registry()
    mappings = []
    candidates = []
    python_candidates = []
    for hypothesis in paper.hypotheses:
        mapping = map_hypothesis(paper.paper_id, hypothesis, registry)
        mappings.append(mapping)
        candidates.extend(
            generate_candidates(
                paper.paper_id,
                hypothesis,
                mapping,
                region=regions[0],
                universe=universes[0],
                delay=delays[0],
            )
        )
        if args.slm_proposal:
            proposal = propose_candidate(provider, paper.paper_id, hypothesis, mapping,
                                         region=regions[0], universe=universes[0], delay=delays[0])
            if proposal is not None:
                candidates.append(proposal)
        python_candidates.extend(
            generate_python_candidates(
                paper.paper_id,
                hypothesis,
                region=regions[0],
                universe=universes[0],
                delay=delays[0],
                neutralization=args.neutralizations[0],
            )
        )
    candidates = expand_candidates(
        candidates + python_candidates,
        regions=regions,
        universes=universes,
        delays=delays,
        neutralizations=args.neutralizations,
    )
    valid_candidates, validation = validate_candidates(candidates)
    planned = plan_simulations(
        valid_candidates,
        budget=SimulationBudget(max_submissions=args.budget),
        known_hashes=set(CandidateCache(args.cache).records),
    )
    bundle = DryRunBundle(
        paper=paper,
        mappings=mappings,
        candidates=valid_candidates,
        simulation_plan=[item.__dict__ for item in planned],
    )
    output = bundle.to_dict()
    output["fast_expression_candidates"] = [item.to_dict() for item in valid_candidates if item.language == "FASTEXPR"]
    output["python_alpha_candidates"] = [item.to_dict() for item in valid_candidates if item.language == "PYTHON"]
    output["validation"] = [item.__dict__ for item in validation]
    output["rejected_candidate_count"] = len(candidates) - len(valid_candidates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.output}; generated {len(candidates)} candidates, "
        f"accepted {len(valid_candidates)}. No simulations submitted."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
