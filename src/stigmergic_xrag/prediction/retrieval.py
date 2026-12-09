
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .artifacts import InferenceArtifacts
from .features import StartupFeatures


@dataclass
class RetrievalResult:

    candidates: pd.DataFrame

    candidate_features: np.ndarray

    target_features: np.ndarray

    eligible_population: int

    prediction_date: str

    def summary(self):

        labels = self.candidates["label"]

        return {
            "prediction_date":
                self.prediction_date,

            "eligible_population":
                self.eligible_population,

            "retrieved_candidates":
                len(self.candidates),

            "successful_candidates":
                int(labels.eq(1).sum()),

            "failed_candidates":
                int(labels.eq(0).sum()),

            "maximum_relevance":
                float(
                    self.candidates["relevance"].max()
                ),

            "minimum_relevance":
                float(
                    self.candidates["relevance"].min()
                ),

            "mean_relevance":
                float(
                    self.candidates["relevance"].mean()
                )
        }


class HistoricalRetriever:

    def __init__(
        self,
        artifacts: InferenceArtifacts
    ):

        self.artifacts = artifacts

        self.config = artifacts.manifest[
            "retrieval"
        ]

        self.candidate_k = int(
            self.config["candidate_k"]
        )

        self.context_k = int(
            self.config["context_k"]
        )

        self.standard_weight = float(
            self.config["standard_similarity_weight"]
        )

        self.predictive_weight = float(
            self.config["predictive_similarity_weight"]
        )

        if not np.isclose(
            self.standard_weight
            + self.predictive_weight,
            1.0
        ):

            raise ValueError(
                "Retrieval similarity weights "
                "must sum to one."
            )

    # ========================================================
    # Target preprocessing
    # ========================================================

    def retrieve(
        self,
        startup: StartupFeatures,
        exclude_company_id=None
    ):

        return self.retrieve_raw(

            raw_features=startup.to_numpy(),

            prediction_date=startup.prediction_date,

            exclude_company_id=exclude_company_id

        )

    # ========================================================
    # Historical retrieval
    # ========================================================

    def retrieve_raw(
        self,
        raw_features,
        prediction_date,
        exclude_company_id=None
    ):

        prediction_date = pd.Timestamp(
            prediction_date
        )

        minimum_date = pd.Timestamp(
            self.artifacts.manifest[
                "minimum_supported_prediction_date"
            ]
        )

        if pd.isna(prediction_date):

            raise ValueError(
                "Prediction date is missing."
            )

        if prediction_date < minimum_date:

            raise ValueError(
                "Prediction date precedes the frozen "
                "historical training cutoff."
            )

        target = self.artifacts.transform(
            raw_features
        )

        if target.shape != (1, 8):

            raise ValueError(
                "Retrieval requires exactly one target."
            )

        historical = self.artifacts.historical

        # Historical labels must be known by the
        # target company's prediction date.

        eligible = (
            historical["prediction_date"]
            .lt(prediction_date)
            &
            historical["outcome_date"]
            .lt(prediction_date)
        )

        if exclude_company_id is not None:

            eligible = (
                eligible
                &
                historical["company_id"].ne(
                    exclude_company_id
                )
            )

        eligible_indices = np.flatnonzero(
            eligible.to_numpy()
        )

        eligible_count = len(eligible_indices)

        if eligible_count < self.candidate_k:

            raise ValueError(
                f"Insufficient historical candidates: "
                f"{eligible_count}; "
                f"{self.candidate_k} required."
            )

        historical_matrix = (
            self.artifacts.historical_features[
                eligible_indices
            ]
        )

        # ----------------------------------------------------
        # Standard Euclidean similarity
        # ----------------------------------------------------

        differences = historical_matrix - target

        squared_differences = differences ** 2

        standard_distance = np.sqrt(
            squared_differences.sum(axis=1)
        )

        standard_similarity = (
            1.0 / (1.0 + standard_distance)
        )

        # ----------------------------------------------------
        # Predictive-weighted similarity
        # ----------------------------------------------------

        predictive_distance = np.sqrt(
            len(self.artifacts.predictive_weights)
            *
            np.sum(
                squared_differences
                * self.artifacts.predictive_weights,
                axis=1
            )
        )

        predictive_similarity = (
            1.0 / (1.0 + predictive_distance)
        )

        # ----------------------------------------------------
        # Blended relevance
        # ----------------------------------------------------

        relevance = (
            self.standard_weight
            * standard_similarity
            +
            self.predictive_weight
            * predictive_similarity
        )

        if not np.isfinite(relevance).all():

            raise RuntimeError(
                "Retrieval produced invalid relevance scores."
            )

        # Preserve historical row order for exact ties.

        ranking = np.argsort(
            -relevance,
            kind="stable"
        )[:self.candidate_k]

        selected_indices = (
            eligible_indices[ranking]
        )

        candidates = historical.iloc[
            selected_indices
        ].copy().reset_index(drop=True)

        candidates["candidate_rank"] = np.arange(
            1,
            len(candidates) + 1
        )

        candidates["standard_distance"] = (
            standard_distance[ranking]
        )

        candidates["predictive_distance"] = (
            predictive_distance[ranking]
        )

        candidates["standard_similarity"] = (
            standard_similarity[ranking]
        )

        candidates["predictive_similarity"] = (
            predictive_similarity[ranking]
        )

        candidates["relevance"] = (
            relevance[ranking]
        )

        candidate_features = (
            self.artifacts.historical_features[
                selected_indices
            ].copy()
        )

        # ----------------------------------------------------
        # Retrieval integrity checks
        # ----------------------------------------------------

        assert len(candidates) == self.candidate_k

        assert candidates["company_id"].is_unique

        assert candidates["outcome_date"].lt(
            prediction_date
        ).all()

        assert candidates["prediction_date"].lt(
            prediction_date
        ).all()

        assert candidates[
            "relevance"
        ].is_monotonic_decreasing

        assert candidate_features.shape == (
            self.candidate_k,
            8
        )

        assert candidates["relevance"].between(
            0,
            1
        ).all()

        return RetrievalResult(

            candidates=candidates,

            candidate_features=candidate_features,

            target_features=target,

            eligible_population=eligible_count,

            prediction_date=prediction_date.date().isoformat()

        )
