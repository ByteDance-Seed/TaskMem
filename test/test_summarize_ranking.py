import json
import tempfile
import unittest
from pathlib import Path

from summarize_ranking import USEFULNESS_METRIC_DEFAULT, summarize


class SummaryTests(unittest.TestCase):
    def test_count_files_with_disjoint_metrics_once_each(self):
        with tempfile.TemporaryDirectory() as folder:
            for i, row in enumerate([{"num_correct": 2}, {"num_wrong": 1}, {"num_correct": 4, "num_wrong": 3}]):
                path = Path(folder) / f"{i}_eval.json"
                path.write_text(json.dumps({"by_step": {"5": row}}))
            result = summarize([folder], "*_eval.json", USEFULNESS_METRIC_DEFAULT)
            step = result["per_step"]["5"]
            self.assertEqual(step["count_files"], 3)
            self.assertEqual(step["num_correct_mean"], 3)
            self.assertEqual(step["num_error_mean"], 2)
            self.assertEqual(step["num_correct_minus_num_error_mean"], 1)

    def test_include_steps_with_only_memory_ratios(self):
        with tempfile.TemporaryDirectory() as folder:
            row = {"num_memory": 4, "num_redundant": 1, "num_gemini_correct": 2}
            path = Path(folder) / "one_eval.json"
            path.write_text(json.dumps({"by_step": {"10": row}}))
            result = summarize([folder], "*_eval.json", USEFULNESS_METRIC_DEFAULT)
            step = result["per_step"]["10"]
            self.assertEqual(step["count_files"], 1)
            self.assertEqual(step["num_gemini_mean"], 0.5)
            self.assertEqual(step["num_redundancy_mean"], 0.25)
