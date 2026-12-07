"""Audit six revised methods and complete paired companies.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 329; execution_count=144
#cell 298

completion_records = []

for method in NEW_METHODS:

    completed = sum(

        get_cached_prediction_v2(
            query_id,
            method
        ) is not None

        for query_id in REVISED_EVALUATION_IDS
    )

    completion_records.append({
        "method": method,
        "expected": 58,
        "completed": completed,
        "remaining": 58 - completed,
        "completion_percentage": (
            completed / 58 * 100
        )
    })

revised_completion_df = pd.DataFrame(
    completion_records
)

display(
    revised_completion_df.round(2)
)

complete_revised_ids = [

    query_id

    for query_id in REVISED_EVALUATION_IDS

    if all(

        get_cached_prediction_v2(
            query_id,
            method
        ) is not None

        for method in NEW_METHODS
    )
]

print(
    "\nFully evaluated companies:",
    len(complete_revised_ids),
    "/ 58"
)

print(
    "Successful new predictions:",
    revised_completion_df["completed"].sum(),
    "/ 348"
)

revised_completion_df.to_csv(
    REVISED_DIR / "revised_completion_audit.csv",
    index=False
)

if len(complete_revised_ids) == 58:

    print("\nPASS: Full revised experiment completed.")

else:

    print("\nPARTIAL: Resume inference when quota is available.")
