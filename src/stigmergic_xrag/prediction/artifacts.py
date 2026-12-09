
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import ORIGINAL_FEATURES


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_ARTIFACT_DIR = (
    PROJECT_ROOT / "artifacts/inference"
)


class ArtifactValidationError(RuntimeError):
    """Invalid or inconsistent inference artifacts."""


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


class InferenceArtifacts:

    def __init__(self, artifact_dir=None):

        self.artifact_dir = Path(
            artifact_dir or DEFAULT_ARTIFACT_DIR
        ).resolve()

        self.manifest = self._load_manifest()

        self._verify_checksums()

        self.historical = pd.read_csv(
            self.artifact_dir
            / "historical_population.csv"
        )

        for column in [
            "prediction_date",
            "outcome_date",
            "outcome_deadline"
        ]:

            self.historical[column] = pd.to_datetime(
                self.historical[column],
                errors="raise"
            )

        self.historical_features = np.load(
            self.artifact_dir
            / "historical_features.npy",
            allow_pickle=False
        )

        self.imputer = joblib.load(
            self.artifact_dir
            / "imputer.joblib"
        )

        self.scaler = joblib.load(
            self.artifact_dir
            / "scaler.joblib"
        )

        self.weighted_lr = joblib.load(
            self.artifact_dir
            / "weighted_lr.joblib"
        )

        weights = pd.read_csv(
            self.artifact_dir
            / "predictive_feature_weights.csv"
        )

        self.predictive_weights = (
            weights
            .set_index("feature")
            .loc[
                ORIGINAL_FEATURES,
                "predictive_weight"
            ]
            .to_numpy(dtype=float)
        )

        self._validate_artifacts()

    # ========================================================
    # Manifest and integrity checks
    # ========================================================

    def _load_manifest(self):

        path = self.artifact_dir / "manifest.json"

        if not path.is_file():

            raise FileNotFoundError(
                f"Inference manifest not found: {path}"
            )

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    def _verify_checksums(self):

        required = {
            "historical_population.csv",
            "historical_features.npy",
            "imputer.joblib",
            "scaler.joblib",
            "weighted_lr.joblib",
            "predictive_feature_weights.csv",
        }

        hashes = self.manifest.get(
            "artifact_hashes", {}
        )

        if not required.issubset(hashes):

            raise ArtifactValidationError(
                "Manifest does not contain all "
                "required artifact hashes."
            )

        for name in sorted(required):

            path = self.artifact_dir / name

            if not path.is_file():

                raise FileNotFoundError(
                    f"Required artifact missing: {path}"
                )

            actual_hash = sha256_file(path)

            if actual_hash != hashes[name]:

                raise ArtifactValidationError(
                    f"Artifact checksum mismatch: {name}"
                )

    # ========================================================
    # Structural verification
    # ========================================================

    def _validate_artifacts(self):

        expected_features = self.manifest["features"]

        if expected_features != ORIGINAL_FEATURES:

            raise ArtifactValidationError(
                "Feature order differs from the "
                "research configuration."
            )

        if len(self.historical) != 630:

            raise ArtifactValidationError(
                "Expected exactly 630 historical companies."
            )

        if not self.historical["company_id"].is_unique:

            raise ArtifactValidationError(
                "Duplicate historical company IDs."
            )

        if self.historical_features.shape != (630, 8):

            raise ArtifactValidationError(
                "Invalid historical feature matrix shape."
            )

        if not np.isfinite(
            self.historical_features
        ).all():

            raise ArtifactValidationError(
                "Historical matrix contains invalid values."
            )

        expected_labels = {
            1: 474,
            0: 156
        }

        actual_labels = (
            self.historical["label"]
            .value_counts()
            .to_dict()
        )

        if actual_labels != expected_labels:

            raise ArtifactValidationError(
                "Unexpected historical outcome distribution."
            )

        cutoff = pd.Timestamp(
            self.manifest["evaluation_cutoff"]
        )

        if not (
            self.historical["prediction_date"].lt(cutoff)
            &
            self.historical["outcome_date"].lt(cutoff)
        ).all():

            raise ArtifactValidationError(
                "Historical temporal eligibility violation."
            )

        if self.predictive_weights.shape != (8,):

            raise ArtifactValidationError(
                "Expected eight predictive weights."
            )

        if (
            not np.isfinite(
                self.predictive_weights
            ).all()
            or (self.predictive_weights < 0).any()
        ):

            raise ArtifactValidationError(
                "Invalid predictive feature weights."
            )

        if not np.isclose(
            self.predictive_weights.sum(),
            1.0
        ):

            raise ArtifactValidationError(
                "Predictive weights must sum to one."
            )

        if not set(
            self.weighted_lr.classes_
        ) == {0, 1}:

            raise ArtifactValidationError(
                "Unexpected classifier outcome labels."
            )

        # Verify row alignment by reconstructing
        # the historical preprocessed feature matrix.

        raw = self.historical[
            ORIGINAL_FEATURES
        ].to_numpy(dtype=float)

        reconstructed = self.transform(raw)

        if not np.allclose(
            reconstructed,
            self.historical_features,
            rtol=1e-9,
            atol=1e-10
        ):

            raise ArtifactValidationError(
                "Historical records and numerical matrix "
                "are inconsistent."
            )

    # ========================================================
    # Frozen P2 preprocessing
    # ========================================================

    def transform(self, raw_features):

        raw = np.asarray(
            raw_features,
            dtype=np.float64
        )

        if raw.ndim == 1:

            raw = raw.reshape(1, -1)

        if raw.ndim != 2 or raw.shape[1] != 8:

            raise ValueError(
                "Expected a numerical matrix with "
                "eight feature columns."
            )

        if np.isinf(raw).any():

            raise ValueError(
                "Infinite raw feature values are not supported."
            )

        observed = raw[~np.isnan(raw)]

        if (observed < 0).any():

            raise ValueError(
                "Negative raw features are not supported."
            )

        log_features = np.log1p(raw)

        imputed = self.imputer.transform(
            log_features
        )

        transformed = self.scaler.transform(
            imputed
        )

        if not np.isfinite(transformed).all():

            raise ArtifactValidationError(
                "Preprocessing produced invalid values."
            )

        return transformed

    def summary(self):

        return {
            "artifact_version":
                self.manifest["artifact_version"],

            "configuration":
                self.manifest["configuration"],

            "historical_companies":
                len(self.historical),

            "feature_dimensions":
                list(self.historical_features.shape),

            "historical_successes":
                int(self.historical["label"].eq(1).sum()),

            "historical_failures":
                int(self.historical["label"].eq(0).sum()),

            "predictive_weight_sum":
                float(self.predictive_weights.sum()),

            "checksums_verified": True,

            "matrix_alignment_verified": True
        }
