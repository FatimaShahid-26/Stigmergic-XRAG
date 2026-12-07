"""Recover original comparator predictions and audit revised evidence overlap.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 299; execution_count=111
original_method_mapping = {
    "ZeroShot": "ZeroShot",
    "Top10": "Original_Top10",
    "ACO": "Original_ACO"
}

reusable_predictions = paired_llm_results[
    paired_llm_results["method"].isin(
        original_method_mapping
    )
].copy()

reusable_predictions = reusable_predictions[
    reusable_predictions["query_id"].isin(
        REVISED_EVALUATION_IDS
    )
].copy()

reusable_predictions["original_method"] = (
    reusable_predictions["method"]
)

reusable_predictions["method"] = (
    reusable_predictions["method"]
    .map(original_method_mapping)
)

assert len(reusable_predictions) == 174

assert not reusable_predictions.duplicated(
    ["query_id", "method"]
).any()

assert reusable_predictions.groupby(
    "method"
)["query_id"].nunique().eq(58).all()

assert reusable_predictions["model"].eq(
    LLM_MODEL
).all()

reusable_predictions["inference_source"] = (
    "original_cached_prediction"
)

reusable_predictions.to_csv(
    REVISED_DIR / "reusable_predictions.csv",
    index=False
)

display(
    reusable_predictions.groupby(
        "method"
    )["query_id"].nunique()
)

print(
    "\nReusable predictions:",
    len(reusable_predictions)
)

print("API requests saved:", 174)

print("\nPASS: Original predictions recovered.")


# Original notebook index 300; execution_count=112
context_sets = {}

for (query_id, method), group in (
    revised_selected_contexts.groupby(
        ["query_id", "method"]
    )
):

    context_sets[(query_id, method)] = set(
        group["candidate_id"]
    )


overlap_records = []

for query_id in REVISED_EVALUATION_IDS:

    proposed = context_sets[
        (query_id, "Revised_ACO")
    ]

    for method in NEW_METHODS:

        if method == "Revised_ACO":
            continue

        comparator = context_sets[
            (query_id, method)
        ]

        overlap = len(
            proposed & comparator
        )

        union = len(
            proposed | comparator
        )

        overlap_records.append({

            "query_id": query_id,

            "comparator": method,

            "shared_peers": overlap,

            "identical_context":
                overlap == CONTEXT_K,

            "jaccard_similarity":
                overlap / union
        })


context_overlap_df = pd.DataFrame(
    overlap_records
)

context_overlap_summary = (
    context_overlap_df.groupby("comparator")
    .agg(

        mean_shared_peers=(
            "shared_peers", "mean"
        ),

        identical_contexts=(
            "identical_context", "sum"
        ),

        identical_context_rate=(
            "identical_context", "mean"
        ),

        mean_jaccard_similarity=(
            "jaccard_similarity", "mean"
        )
    )
)

display(context_overlap_summary.round(4))

context_overlap_df.to_csv(
    REVISED_DIR / "context_overlap.csv",
    index=False
)

print("\nPASS: Context overlap audit completed.")


# Original notebook index 305; execution_count=117
ordered_context_lookup = {}

for (query_id, method), group in (
    revised_selected_contexts.groupby(
        ["query_id", "method"]
    )
):

    ordered_context_lookup[
        (query_id, method)
    ] = tuple(

        group.sort_values(
            "context_position"
        )["candidate_id"]

    )


ordered_overlap_records = []

for query_id in REVISED_EVALUATION_IDS:

    proposed = ordered_context_lookup[
        (query_id, "Revised_ACO")
    ]

    for method in NEW_METHODS:

        if method == "Revised_ACO":
            continue

        comparator = ordered_context_lookup[
            (query_id, method)
        ]

        ordered_overlap_records.append({

            "query_id": query_id,

            "comparator": method,

            "identical_evidence_set":
                set(proposed) == set(comparator),

            "identical_evidence_order":
                proposed == comparator
        })


ordered_overlap_df = pd.DataFrame(
    ordered_overlap_records
)

ordered_overlap_summary = (
    ordered_overlap_df.groupby("comparator")
    .agg(

        identical_sets=(
            "identical_evidence_set",
            "sum"
        ),

        identical_ordered_contexts=(
            "identical_evidence_order",
            "sum"
        )
    )
)

display(ordered_overlap_summary)

ordered_overlap_df.to_csv(
    REVISED_DIR /
    "ordered_context_overlap.csv",
    index=False
)

print("\nPASS: Ordered context audit completed.")
