
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)


from stigmergic_xrag.prediction.features import (
    StartupInput,
    build_startup_features,
    ORIGINAL_FEATURES
)

from stigmergic_xrag.prediction.artifacts import (
    InferenceArtifacts
)

from stigmergic_xrag.prediction.retrieval import (
    HistoricalRetriever
)


class TestLiveRetrieval(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.artifacts = InferenceArtifacts()

        cls.retriever = HistoricalRetriever(
            cls.artifacts
        )

        cls.startup = build_startup_features(
            StartupInput(
                total_funding=1500000,
                funding_rounds=2,
                company_age=3,
                milestones=4,
                relationships=8,
                distinct_people=6,
                funding_amount_coverage=1.0,
                prediction_date="2010-06-15"
            )
        )

        cls.result = cls.retriever.retrieve(
            cls.startup
        )

    def test_historical_population(self):

        self.assertEqual(
            len(self.artifacts.historical),
            630
        )

    def test_predictive_weights(self):

        self.assertAlmostEqual(
            self.artifacts.predictive_weights.sum(),
            1.0
        )

    def test_target_shape(self):

        self.assertEqual(
            self.result.target_features.shape,
            (1, 8)
        )

    def test_candidate_count(self):

        self.assertEqual(
            len(self.result.candidates),
            50
        )

    def test_candidate_matrix_shape(self):

        self.assertEqual(
            self.result.candidate_features.shape,
            (50, 8)
        )

    def test_unique_candidates(self):

        self.assertTrue(
            self.result.candidates[
                "company_id"
            ].is_unique
        )

    def test_temporal_eligibility(self):

        prediction_date = pd.Timestamp(
            self.startup.prediction_date
        )

        self.assertTrue(
            self.result.candidates[
                "outcome_date"
            ].lt(prediction_date).all()
        )

    def test_relevance_range(self):

        self.assertTrue(
            self.result.candidates[
                "relevance"
            ].between(0, 1).all()
        )

    def test_descending_ranking(self):

        self.assertTrue(
            self.result.candidates[
                "relevance"
            ].is_monotonic_decreasing
        )

    def test_blended_similarity(self):

        candidates = self.result.candidates

        expected = (
            0.75 * candidates[
                "standard_similarity"
            ]
            +
            0.25 * candidates[
                "predictive_similarity"
            ]
        )

        np.testing.assert_allclose(
            candidates["relevance"],
            expected
        )

    def test_deterministic_retrieval(self):

        second = self.retriever.retrieve(
            self.startup
        )

        self.assertEqual(
            self.result.candidates[
                "company_id"
            ].tolist(),

            second.candidates[
                "company_id"
            ].tolist()
        )

        np.testing.assert_allclose(
            self.result.candidates["relevance"],
            second.candidates["relevance"]
        )


    def test_matrix_alignment(self):

        raw = self.result.candidates[
            ORIGINAL_FEATURES
        ].to_numpy(dtype=float)

        expected = self.artifacts.transform(raw)

        # Allow negligible cross-platform floating-point
        # differences while preserving numerical alignment.

        np.testing.assert_allclose(
            expected,
            self.result.candidate_features,
            rtol=1e-9,
            atol=1e-10
        )


    def test_exclude_company(self):

        excluded_id = (
            self.result.candidates
            .iloc[0]["company_id"]
        )

        result = self.retriever.retrieve(
            self.startup,
            exclude_company_id=excluded_id
        )

        self.assertNotIn(
            excluded_id,

            result.candidates[
                "company_id"
            ].tolist()
        )

        self.assertEqual(
            len(result.candidates),
            50
        )

    def test_missing_feature_preprocessing(self):

        raw = np.array([[
            np.nan,
            2,
            np.nan,
            np.nan,
            4,
            np.nan,
            8,
            np.nan
        ]])

        processed = self.artifacts.transform(raw)

        self.assertEqual(
            processed.shape,
            (1, 8)
        )

        self.assertTrue(
            np.isfinite(processed).all()
        )

    def test_unsupported_prediction_date(self):

        with self.assertRaises(ValueError):

            self.retriever.retrieve_raw(
                self.startup.to_numpy(),
                prediction_date="2009-06-01"
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
