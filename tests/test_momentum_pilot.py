from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from pipeline.momentum_pilot import prepare_pilot, verify_live_inputs


class MomentumPilotTests(unittest.TestCase):
    def test_verification_requires_exact_live_catalog_names(self):
        with patch("ace_lib.get_datafields", return_value=pd.DataFrame([{"id": "returns", "description": "daily returns", "coverage": 0.9}])), \
             patch("ace_lib.get_operators", return_value=pd.DataFrame([{"name": "rank"}, {"name": "ts_mean"}])):
            catalog = verify_live_inputs(object())
        self.assertEqual(catalog["field"], "returns")
        self.assertEqual(catalog["field_coverage"], 0.9)
        with patch("ace_lib.get_datafields", return_value=pd.DataFrame([{"id": "other"}])), \
             patch("ace_lib.get_operators", return_value=pd.DataFrame([{"name": "rank"}, {"name": "ts_mean"}])):
            with self.assertRaises(RuntimeError):
                verify_live_inputs(object())

    def test_pilot_is_four_distinct_dry_run_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "research" / "inbox"
            source = root / "source" / "dry_run.json"
            source.parent.mkdir(parents=True)
            source.write_text(json.dumps({"paper": {"paper_id": "p", "hypotheses": [
                {"hypothesis_id": "p_h001", "statement": "Past returns predict future returns",
                 "holding_horizon": "3 to 12 months"}]}}))
            output = root / "pilot" / "dry_run.json"
            catalog = {"field": "returns", "operators": ["rank", "ts_mean"],
                       "region": "USA", "universe": "TOP3000", "delay": 1}
            result = prepare_pilot(source, output, live_catalog=catalog)
            self.assertEqual(len(result["candidates"]), 4)
            self.assertEqual(sum(row["action"] == "submit" for row in result["simulation_plan"]), 4)
            self.assertTrue(all(row["language"] == "FASTEXPR" for row in result["candidates"]))
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
