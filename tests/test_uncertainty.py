"""Tests for token entropy, ECE, Brier score, and ROC-AUC utilities."""

from __future__ import annotations

import math
import unittest

from offline_first_llm.uncertainty import (
    brier_score,
    expected_calibration_error,
    roc_auc,
    sequence_uncertainty_stats,
    token_entropy,
)


class TestUncertaintyMetrics(unittest.TestCase):
    def test_token_entropy_uniform_vs_peaked(self) -> None:
        uniform = token_entropy({"a": -1.0, "b": -1.0})
        self.assertAlmostEqual(uniform, math.log(2.0), places=6)

        peaked = token_entropy({"a": 0.0, "b": -50.0})
        self.assertLess(peaked, 1e-6)

    def test_sequence_uncertainty_stats_openai_format(self) -> None:
        records = [
            {
                "token": "The",
                "logprob": -0.1,
                "top_logprobs": [
                    {"token": "The", "logprob": -0.1},
                    {"token": "A", "logprob": -2.3},
                ],
            },
            {
                "token": "rate",
                "logprob": -0.7,
                "top_logprobs": [
                    {"token": "rate", "logprob": -0.7},
                    {"token": "price", "logprob": -0.7},
                ],
            },
        ]
        stats = sequence_uncertainty_stats(records)
        self.assertIsNotNone(stats)
        assert stats is not None
        self.assertEqual(stats.token_count, 2)
        self.assertAlmostEqual(stats.mean_nll, 0.4, places=6)
        self.assertAlmostEqual(stats.max_entropy, math.log(2.0), places=6)

    def test_ece_and_brier(self) -> None:
        self.assertAlmostEqual(expected_calibration_error([0.0, 1.0], [0, 1]), 0.0, places=6)
        self.assertAlmostEqual(brier_score([0.0, 1.0], [0, 1]), 0.0, places=6)
        self.assertAlmostEqual(expected_calibration_error([0.9, 0.9], [0, 0]), 0.9, places=6)

    def test_roc_auc_cases(self) -> None:
        self.assertAlmostEqual(roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) or 0.0, 1.0, places=6)
        self.assertAlmostEqual(roc_auc([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1]) or 0.0, 0.5, places=6)
        self.assertIsNone(roc_auc([0.2, 0.8], [1, 1]))


if __name__ == "__main__":
    unittest.main()
