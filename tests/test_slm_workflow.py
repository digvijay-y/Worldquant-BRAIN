from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.providers import OllamaProvider, ProviderConfig, ProviderError, provider_from_environment
from pipeline.slm_training import export_splits
from pipeline.slm_candidates import propose_candidate
from pipeline.map_to_brain import load_default_registry, map_hypothesis
from pipeline.schemas import Hypothesis


class SlmWorkflowTests(unittest.TestCase):
    def test_slm_proposal_requires_verified_expression_tokens(self):
        hypothesis = Hypothesis("h", "Returns persist", required_inputs=["returns"],
                                candidate_formulas=["rank(returns)"])
        mapping = map_hypothesis("p", hypothesis, load_default_registry())
        class Provider:
            expression = "rank(returns)"
            def propose_expression(self, prompt):
                return self.expression
        provider = Provider()
        candidate = propose_candidate(provider, "p", hypothesis, mapping,
                                      region="USA", universe="TOP3000", delay=1)
        self.assertEqual(candidate.expression, "rank(returns)")
        provider.expression = "rank(secret_field)"
        self.assertIsNone(propose_candidate(provider, "p", hypothesis, mapping,
                                            region="USA", universe="TOP3000", delay=1))

    def test_ollama_provider_uses_local_json_contract(self):
        provider = provider_from_environment("ollama", "qwen2.5:1.5b")
        class Reply:
            ok = True
            def json(self):
                return {"response": '{"hypotheses": []}'}
        with patch("pipeline.providers.requests.post", return_value=Reply()) as post:
            self.assertEqual(provider.generate("prompt"), '{"hypotheses": []}')
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:11434/api/generate")
        self.assertFalse(post.call_args.kwargs["json"]["stream"])
        with self.assertRaises(ProviderError):
            OllamaProvider(ProviderConfig("ollama", "m", ""), "https://remote.example")

    def test_training_export_excludes_unevaluated_and_unknown_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job_dir = root / "inbox" / "job"
            job_dir.mkdir(parents=True)
            job = {"paper": {"paper_id": "p", "hypotheses": [{"hypothesis_id": "h", "statement": "Revenue predicts returns"}]},
                   "mappings": [{"hypothesis_id": "h", "fields": [{"status": "verified", "resolved": "revenue"}], "operators": []}]}
            (job_dir / "dry_run.json").write_text(json.dumps(job))
            record = {"paper_id": "p", "hypothesis_id": "h", "alpha_id": "A1", "category": "fundamental",
                      "payload": {"regular": "rank(revenue)", "settings": {"language": "FASTEXPR", "region": "USA"}},
                      "evaluation": {"status": "passed", "metrics": {"selection_split": "train"}}}
            (job_dir / "candidates.json").write_text(json.dumps({"one": record, "two": {**record, "alpha_id": ""}}))
            counts = export_splits(root, root / "out")
            self.assertEqual(sum(counts.values()), 1)
            rows = [line for name in ("train", "validation") for line in (root / "out" / f"{name}.jsonl").read_text().splitlines()]
            self.assertIn("Revenue predicts returns", rows[0])
            self.assertNotIn("A1", rows[0])


if __name__ == "__main__":
    unittest.main()
