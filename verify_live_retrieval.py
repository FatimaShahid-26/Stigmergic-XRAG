
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

from stigmergic_xrag.prediction.features import (
    ORIGINAL_FEATURES
)

from stigmergic_xrag.prediction.artifacts import (
    InferenceArtifacts
)

from stigmergic_xrag.prediction.retrieval import (
    HistoricalRetriever
)


# ============================================================
# Configuration
# ============================================================

SOURCE_ROOT = (
    PROJECT_ROOT / "../../Stigmergic-XRAG"
).resolve()

REPRODUCTION_ROOT = (
    PROJECT_ROOT / "../../Stigmergic-XRAG_Reproduction"
).resolve()

RAW_FEATURES_PATH = (
    SOURCE_ROOT
    / "data/processed/primary_2013"
    / "original_features_raw.csv"
)

REFERENCE_PATH = (
    REPRODUCTION_ROOT
    / "results/revised_evaluation"
    / "revised_candidates.csv"
)

RTOL = 1e-8
ATOL = 1e-10


# ============================================================
# Identify the revised predictive retrieval pool
# ============================================================

def identify_predictive_pool(reference):

    print("\nAvailable reference pools:")

    matching_pools = []

    for pool, group in reference.groupby("pool"):

        expected = (
            0.75 * group["standard_similarity"]
            +
            0.25 * group["predictive_similarity"]
        )

        matches = np.allclose(
            group["ranking_score"],
            expected,
            rtol=RTOL,
            atol=ATOL
        )

        print(
            f"  {pool}: "
            f"{len(group)} records | "
            f"Blended similarity: {matches}"
        )

        if matches:
            matching_pools.append(pool)

    if len(matching_pools) != 1:

        raise RuntimeError(
            "Could not uniquely identify the "
            "predictive retrieval pool."
        )

    return matching_pools[0]


# ============================================================
# Main verification
# ============================================================

def main():

    print("=" * 75)
    print("LIVE RETRIEVAL — RESEARCH RECONCILIATION")
    print("=" * 75)

    raw = pd.read_csv(RAW_FEATURES_PATH)

    reference = pd.read_csv(REFERENCE_PATH)

    assert raw["company_id"].is_unique
    assert len(reference) == 5800

    raw = raw.set_index("company_id")

    predictive_pool = identify_predictive_pool(
        reference
    )

    reference = reference[
        reference["pool"].eq(predictive_pool)
    ].copy()

    query_ids = sorted(
        reference["query_id"].unique()
    )

    assert len(query_ids) == 58
    assert len(reference) == 2900

    print("\nSelected pool:", predictive_pool)

    print("Reference companies:", len(query_ids))

    print("Reference candidates:", len(reference))

    artifacts = InferenceArtifacts()

    retriever = HistoricalRetriever(artifacts)

    exact_rank_matches = 0

    exact_candidate_set_matches = 0

    complete_score_matches = 0

    complete_label_matches = 0

    maximum_score_difference = 0.0

    total_matching_candidates = 0

    mismatches = []

    # ========================================================
    # Verify every historical query
    # ========================================================

    for query_id in query_ids:

        target = raw.loc[query_id]

        raw_features = (
            target[ORIGINAL_FEATURES]
            .to_numpy(dtype=float)
            .reshape(1, -1)
        )

        result = retriever.retrieve_raw(
            raw_features=raw_features,
            prediction_date=target["prediction_date"],
            exclude_company_id=query_id
        )

        generated = (
            result.candidates
            .sort_values("candidate_rank")
            .copy()
        )

        expected = (
            reference[
                reference["query_id"].eq(query_id)
            ]
            .sort_values("candidate_rank")
            .copy()
        )

        assert len(generated) == 50
        assert len(expected) == 50

        assert expected["candidate_id"].is_unique

        generated_ids = generated[
            "company_id"
        ].tolist()

        expected_ids = expected[
            "candidate_id"
        ].tolist()

        same_order = generated_ids == expected_ids

        same_set = (
            set(generated_ids)
            ==
            set(expected_ids)
        )

        overlap = len(
            set(generated_ids)
            &
            set(expected_ids)
        )

        total_matching_candidates += overlap

        exact_rank_matches += int(same_order)

        exact_candidate_set_matches += int(same_set)

        # ----------------------------------------------------
        # Compare candidates by identity, not row position.
        # This prevents tied rankings from creating false
        # numerical score mismatches.
        # ----------------------------------------------------

        comparison = generated.merge(
            expected,
            left_on="company_id",
            right_on="candidate_id",
            how="inner",
            suffixes=("_live", "_reference"),
            validate="one_to_one"
        )

        score_pairs = [
            (
                "standard_similarity_live",
                "standard_similarity_reference"
            ),
            (
                "predictive_similarity_live",
                "predictive_similarity_reference"
            ),
            (
                "relevance",
                "ranking_score"
            )
        ]

        score_match = len(comparison) == 50

        for live_column, ref_column in score_pairs:

            if comparison.empty:

                score_match = False

                continue

            differences = np.abs(
                comparison[live_column]
                -
                comparison[ref_column]
            )

            maximum_score_difference = max(
                maximum_score_difference,
                float(differences.max())
            )

            score_match = (
                score_match
                and np.allclose(
                    comparison[live_column],
                    comparison[ref_column],
                    rtol=RTOL,
                    atol=ATOL
                )
            )

        labels_match = (
            len(comparison) == 50
            and comparison["label"].eq(
                comparison["candidate_label"]
            ).all()
        )

        complete_score_matches += int(score_match)

        complete_label_matches += int(labels_match)

        if not (
            same_order
            and same_set
            and score_match
            and labels_match
        ):

            mismatches.append({
                "query_id": query_id,
                "matching_candidates": overlap,
                "exact_ranking": same_order,
                "exact_candidate_set": same_set,
                "matching_scores": score_match,
                "matching_labels": labels_match
            })

            # Print detailed ranking differences for
            # the first three mismatched queries only.

            if len(mismatches) <= 3:

                print(
                    f"\nRanking diagnostic: {query_id}"
                )

                rank_comparison = pd.DataFrame({
                    "rank": range(1, 51),
                    "live_id": generated_ids,
                    "reference_id": expected_ids,
                    "live_score":
                        generated["relevance"].to_numpy(),
                    "reference_score":
                        expected["ranking_score"].to_numpy()
                })

                differences = rank_comparison[
                    rank_comparison["live_id"]
                    !=
                    rank_comparison["reference_id"]
                ]

                print(
                    differences.head(10)
                    .to_string(index=False)
                )

                print(
                    "Only in live retrieval:",
                    sorted(
                        set(generated_ids)
                        -
                        set(expected_ids)
                    )
                )

                print(
                    "Only in reference retrieval:",
                    sorted(
                        set(expected_ids)
                        -
                        set(generated_ids)
                    )
                )

    # ========================================================
    # Final reconciliation report
    # ========================================================

    total_queries = len(query_ids)

    print("\n" + "=" * 75)
    print("RECONCILIATION SUMMARY")
    print("=" * 75)

    print(
        f"Exact ordered ranking matches: "
        f"{exact_rank_matches}/{total_queries}"
    )

    print(
        f"Exact candidate set matches: "
        f"{exact_candidate_set_matches}/{total_queries}"
    )

    print(
        f"Complete similarity score matches: "
        f"{complete_score_matches}/{total_queries}"
    )

    print(
        f"Complete historical label matches: "
        f"{complete_label_matches}/{total_queries}"
    )

    print(
        f"Total matching candidates: "
        f"{total_matching_candidates}/2900"
    )

    print(
        f"Maximum absolute score difference: "
        f"{maximum_score_difference:.12e}"
    )

    if mismatches:

        print("\nQueries requiring investigation:")

        print(
            pd.DataFrame(mismatches)
            .to_string(index=False)
        )

    print("\nAPI calls: 0")

    if not mismatches:

        print(
            "\nPASS: LIVE RETRIEVAL MATCHES "
            "THE COMPLETED RESEARCH"
        )

    else:

        print(
            "\nREVIEW REQUIRED: "
            "Retrieval differences detected."
        )

        sys.exit(1)

    print("=" * 75)


if __name__ == "__main__":

    main()
