
import sys
import unittest
from pathlib import Path
from dataclasses import replace

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)


from stigmergic_xrag.prediction.features import (
    StartupInput,
    InputValidationError,
    build_startup_features,
    ORIGINAL_FEATURES,
)


class TestStartupFeatures(unittest.TestCase):

    def setUp(self):

        self.startup = StartupInput(
            total_funding=1500000,
            funding_rounds=2,
            company_age=3,
            milestones=4,
            relationships=8,
            distinct_people=6,
            funding_amount_coverage=1.0,
            prediction_date="2010-06-15"
        )

    def test_complete_input(self):

        features = build_startup_features(
            self.startup
        )

        self.assertAlmostEqual(
            features.funding_velocity,
            500000
        )

        self.assertAlmostEqual(
            features.milestone_velocity,
            4 / 3
        )

        self.assertAlmostEqual(
            features.relationship_density,
            2.0
        )

        self.assertEqual(
            features.evidence_quality,
            1.0
        )

    def test_missing_age(self):

        startup = replace(
            self.startup,
            company_age=None
        )

        features = build_startup_features(
            startup
        )

        self.assertIsNone(
            features.funding_velocity
        )

        self.assertIsNone(
            features.milestone_velocity
        )

        self.assertIsNone(
            features.relationship_density
        )

        self.assertEqual(
            features.valid_age_indicator,
            0
        )

        self.assertEqual(
            features.evidence_quality,
            0.5
        )

    def test_unknown_funding(self):

        startup = replace(
            self.startup,
            total_funding=None,
            funding_amount_coverage=0
        )

        features = build_startup_features(
            startup
        )

        self.assertIsNone(
            features.total_funding
        )

        self.assertIsNone(
            features.funding_velocity
        )

        self.assertEqual(
            features.evidence_quality,
            0.5
        )

    def test_partial_funding(self):

        startup = replace(
            self.startup,
            funding_amount_coverage=0.5
        )

        features = build_startup_features(
            startup
        )

        self.assertAlmostEqual(
            features.evidence_quality,
            0.75
        )

    def test_negative_values(self):

        startup = replace(
            self.startup,
            total_funding=-1000
        )

        with self.assertRaises(
            InputValidationError
        ):

            build_startup_features(startup)

    def test_invalid_coverage(self):

        startup = replace(
            self.startup,
            funding_amount_coverage=1.5
        )

        with self.assertRaises(
            InputValidationError
        ):

            build_startup_features(startup)

    def test_invalid_relationships(self):

        startup = replace(
            self.startup,
            distinct_people=10
        )

        with self.assertRaises(
            InputValidationError
        ):

            build_startup_features(startup)

    def test_invalid_prediction_date(self):

        startup = replace(
            self.startup,
            prediction_date="2008-01-01"
        )

        with self.assertRaises(
            InputValidationError
        ):

            build_startup_features(startup)

    def test_feature_order(self):

        features = build_startup_features(
            self.startup
        )

        self.assertEqual(
            list(features.raw_feature_dict()),
            ORIGINAL_FEATURES
        )

        expected = np.array([[
            1500000,
            2,
            3,
            500000,
            4,
            4 / 3,
            8,
            2
        ]])

        np.testing.assert_allclose(
            features.to_numpy(),
            expected
        )

    def test_missing_numpy_values(self):

        startup = replace(
            self.startup,
            company_age=None
        )

        features = build_startup_features(
            startup
        )

        array = features.to_numpy()

        self.assertEqual(
            array.shape,
            (1, 8)
        )

        self.assertTrue(
            np.isnan(array[0, 2])
        )

        self.assertTrue(
            np.isnan(array[0, 3])
        )

    def test_zero_known_funding(self):

        startup = replace(
            self.startup,
            total_funding=0
        )

        features = build_startup_features(
            startup
        )

        self.assertEqual(
            features.funding_velocity,
            0
        )

    def test_fractional_count(self):

        startup = replace(
            self.startup,
            funding_rounds=2.5
        )

        with self.assertRaises(
            InputValidationError
        ):

            build_startup_features(startup)

    def test_no_funding_history(self):

        startup = replace(
            self.startup,
            funding_rounds=0
        )

        with self.assertRaises(
            InputValidationError
        ):

            build_startup_features(startup)


if __name__ == "__main__":

    unittest.main(verbosity=2)
