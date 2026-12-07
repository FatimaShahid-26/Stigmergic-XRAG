"""Rebuild all 2,849 original ordered evidence payloads.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 318; execution_count=128
context_lookup = {}

for (query_id, method), group in (
    selected_contexts.groupby(
        ["query_id", "method"]
    )
):

    group = group.sort_values(
        "context_position"
    )

    context = []

    for position, row in enumerate(
        group.itertuples(index=False),
        start=1
    ):

        candidate_id = row.candidate_id

        assert candidate_id in historical_labels

        context.append({

            "evidence_id": f"E{position:02d}",

            "features": build_company_evidence(
                candidate_id
            ),

            "historical_outcome": (
                "SUCCESS"
                if historical_labels[candidate_id] == 1
                else "FAILURE"
            )
        })

    assert len(context) == CONTEXT_K

    context_lookup[
        (query_id, method)
    ] = context

assert len(context_lookup) == 407 * 7

print(
    "Original historical contexts:",
    len(context_lookup)
)

print("\nPASS: Original contexts reconstructed.")
