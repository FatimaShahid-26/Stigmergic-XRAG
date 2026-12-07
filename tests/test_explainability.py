import sys
import unittest

from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT_DIR / "src")
)


from stigmergic_xrag.explainability import (
    normalize_citations,
    extract_mentioned_citations,
    evaluate_explanations
)

from stigmergic_xrag.explanation_statistics import (
    paired_binary_test,
    paired_bootstrap,
    build_bootstrap_indices
)

import pandas as pd


class ExplanationTests(unittest.TestCase):

    def test_citation_normalization(self):

        self.assertEqual(

            normalize_citations(
                "['E01', 'E02']"
            ),

            ["E01", "E02"]

        )

        self.assertEqual(

            normalize_citations(
                '["e01", " E02 "]'
            ),

            ["E01", "E02"]

        )

        self.assertEqual(
            normalize_citations("[]"),
            []
        )


    def test_citation_extraction(self):

        self.assertEqual(

            extract_mentioned_citations(
                "Historical peers E01, E02 and e03."
            ),

            {"E01", "E02", "E03"}

        )


    def test_invalid_citation_detection(self):

        predictions = pd.DataFrame([{

            "query_id": "test_company",

            "method": "Revised_ACO",

            "actual_label": 1,

            "prediction": 1,

            "explanation":
                "Similar to E01 and E99.",

            "cited_evidence":
                "['E01', 'E99']",

            "limitations":
                "Limited historical information."

        }])

        evidence_lookup = {

            ("test_company", "Revised_ACO"): {

                f"E{i:02d}"
                for i in range(1, 11)

            }

        }

        result = evaluate_explanations(
            predictions,
            evidence_lookup
        )

        row = result.iloc[0]

        self.assertFalse(
            bool(row["valid_citations"])
        )

        self.assertEqual(
            row["invalid_citation_count"],
            1
        )

        self.assertAlmostEqual(
            row["citation_precision"],
            0.5
        )

        self.assertAlmostEqual(
            row["evidence_utilization"],
            0.1
        )


    def test_zero_shot_metrics(self):

        predictions = pd.DataFrame([{

            "query_id": "test_company",

            "method": "ZeroShot",

            "actual_label": 0,

            "prediction": 0,

            "explanation":
                "Limited funding information.",

            "cited_evidence": "[]",

            "limitations":
                "Missing information."

        }])

        result = evaluate_explanations(
            predictions,
            {}
        )

        row = result.iloc[0]

        self.assertEqual(
            row["available_evidence"],
            0
        )

        self.assertTrue(
            np.isnan(
                row["evidence_utilization"]
            )
        )

        self.assertTrue(
            np.isnan(
                row["citation_precision"]
            )
        )


    def test_paired_binary_statistics(self):

        proposed = [
            True, True, False, True
        ]

        baseline = [
            True, False, True, False
        ]

        result = paired_binary_test(
            proposed,
            baseline
        )

        self.assertEqual(
            result["proposed_only"],
            2
        )

        self.assertEqual(
            result["baseline_only"],
            1
        )

        self.assertEqual(
            result["discordant_pairs"],
            3
        )

        self.assertAlmostEqual(
            result["absolute_difference"],
            0.25
        )


    def test_paired_bootstrap(self):

        proposed = np.array([
            3.0, 4.0, 5.0, 6.0
        ])

        baseline = proposed - 1.0

        labels = np.array([
            0, 0, 1, 1
        ])

        indices = build_bootstrap_indices(
            labels,
            iterations=1000,
            seed=42
        )

        result = paired_bootstrap(
            proposed,
            baseline,
            indices
        )

        self.assertAlmostEqual(
            result["absolute_difference"],
            1.0
        )

        self.assertAlmostEqual(
            result["ci_lower"],
            1.0
        )

        self.assertAlmostEqual(
            result["ci_upper"],
            1.0
        )

        self.assertTrue(
            result["ci_excludes_zero"]
        )


if __name__ == "__main__":
    unittest.main()