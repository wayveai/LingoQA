import unittest
from unittest.mock import patch

import pandas as pd
from click.testing import CliRunner

from evaluate import evaluate


class EvaluationInputTest(unittest.TestCase):
    def test_unmatched_predictions_stop_before_loading_model(self):
        refs = pd.DataFrame([dict(question_id=1, segment_id=2, question="Where?", answer="Left")])
        predictions = pd.DataFrame([dict(question_id=1, segment_id=3, answer="Right")])
        with patch("evaluate.pd.read_parquet", return_value=refs), \
             patch("evaluate.pd.read_csv", return_value=predictions), \
             patch("evaluate.LingoJudge") as judge:
            result = CliRunner().invoke(evaluate, ["--predictions_path", "predictions.csv"])
        judge.assert_not_called()
        self.assertEqual(result.exit_code, 1)
        self.assertIn("No predictions matched", result.output)
