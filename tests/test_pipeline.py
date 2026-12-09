from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pipeline.brain_registry import BrainRegistry
from pipeline.candidates import generate_candidates
from pipeline.evaluation import evaluate, normalize_result
from pipeline.map_to_brain import map_hypothesis
from pipeline.matrix import expand_candidates
from pipeline.scheduler import SimulationBudget, plan_simulations
from pipeline.schemas import Hypothesis
from pipeline.structured_extract import parse_structured_json
from pipeline.validation import validate_candidate


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = BrainRegistry.from_json("pipeline/registries/default_registry.json")

    def test_structured_extraction_preserves_formula(self) -> None:
        payload = {
            "title": "Test",
            "abstract": "Test abstract",
            "hypotheses": [
                {
                    "statement": "Returns predict continuation.",
                    "mechanism": "momentum",
                    "category": "momentum",
                    "holding_horizon": "short",
                    "required_inputs": ["returns"],
                    "candidate_formulas": ["ts_rank(rank(returns), {d})"],
                    "limitations": [],
                    "source_locator": "p. 1",
                }
            ],
        }
        paper = parse_structured_json(json.dumps(payload), paper_id="p", source_path="paper.pdf")
        self.assertEqual(paper.hypotheses[0].candidate_formulas, ["ts_rank(rank(returns), {d})"])

    def test_verified_mapping_generates_candidates(self) -> None:
        hypothesis = Hypothesis(
            "h",
            "momentum",
            category="momentum",
            required_inputs=["returns"],
            candidate_formulas=["ts_rank(rank(returns), {d})"],
        )
        mapping = map_hypothesis("p", hypothesis, self.registry)
        candidates = generate_candidates("p", hypothesis, mapping)
        self.assertEqual(mapping.status, "verified")
        self.assertEqual(len(candidates), 5)
        self.assertTrue(all(validate_candidate(candidate).valid for candidate in candidates))

    def test_lookahead_is_rejected(self) -> None:
        hypothesis = Hypothesis("h", "bad", required_inputs=["returns"], candidate_formulas=["lead(returns)"])
        mapping = map_hypothesis("p", hypothesis, self.registry)
        self.assertEqual(generate_candidates("p", hypothesis, mapping), [])

    def test_matrix_and_budget_are_bounded(self) -> None:
        hypothesis = Hypothesis("h", "momentum", required_inputs=["returns"], candidate_formulas=["rank(returns)"])
        mapping = map_hypothesis("p", hypothesis, self.registry)
        base = generate_candidates("p", hypothesis, mapping)
        expanded = expand_candidates(base, regions=["USA", "CHN"], universes=["TOP3000"], delays=[1])
        plan = plan_simulations(expanded, budget=SimulationBudget(max_submissions=3, reserve=0))
        self.assertEqual(len(expanded), 2)
        self.assertEqual(sum(item.action == "submit" for item in plan), 2)

    def test_evaluation_requires_thresholds(self) -> None:
        raw = {
            "alpha_id": "A1",
            "simulate_data": {"settings": {"region": "USA"}},
            "is_stats": {"fitness": 1.8, "sharpe": 2.1, "turnover": 0.2},
        }
        self.assertEqual(evaluate(normalize_result(raw, category="momentum")).status, "needs_review")


if __name__ == "__main__":
    unittest.main()
