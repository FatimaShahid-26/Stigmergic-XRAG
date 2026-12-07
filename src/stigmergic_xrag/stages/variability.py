"""Identical-message inference variability and ACO/Greedy evidence disagreement.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 349; execution_count=160
from itertools import combinations

identical_message_records = []

for (query_id, message_hash), group in (
    revised_request_df.groupby(
        ["query_id", "message_hash"]
    )
):

    methods = sorted(
        group["method"].unique()
    )

    if len(methods) < 2:
        continue

    for method_a, method_b in combinations(
        methods,
        2
    ):

        prediction_a = int(
            prediction_matrix.loc[
                query_id, method_a
            ]
        )

        prediction_b = int(
            prediction_matrix.loc[
                query_id, method_b
            ]
        )

        identical_message_records.append({

            "query_id": query_id,

            "method_a": method_a,

            "method_b": method_b,

            "prediction_a": prediction_a,

            "prediction_b": prediction_b,

            "prediction_agreement": (
                prediction_a == prediction_b
            )
        })

identical_message_df = pd.DataFrame(
    identical_message_records
)

display(identical_message_df)

print(
    "Identical-prompt comparisons:",
    len(identical_message_df)
)

print(
    "Agreeing predictions:",
    identical_message_df[
        "prediction_agreement"
    ].sum()
)

print(
    "Disagreeing predictions:",
    (~identical_message_df[
        "prediction_agreement"
    ]).sum()
)

print(
    "Prediction agreement rate:",
    round(
        identical_message_df[
            "prediction_agreement"
        ].mean(),
        4
    )
)

identical_message_df.to_csv(
    REVISED_DIR / "identical_prompt_variability.csv",
    index=False
)

print("\nPASS: Identical-prompt variability evaluated.")


# Original notebook index 350; execution_count=161
aco_greedy_records = []

for query_id in REVISED_EVALUATION_IDS:

    aco_context = ordered_context_lookup[
        (query_id, "Revised_ACO")
    ]

    greedy_context = ordered_context_lookup[
        (query_id, "Revised_Greedy")
    ]

    actual = int(label_lookup.loc[query_id])

    aco_prediction = int(
        prediction_matrix.loc[
            query_id, "Revised_ACO"
        ]
    )

    greedy_prediction = int(
        prediction_matrix.loc[
            query_id, "Revised_Greedy"
        ]
    )

    aco_greedy_records.append({

        "query_id": query_id,

        "actual_label": actual,

        "identical_context": (
            aco_context == greedy_context
        ),

        "shared_peers": len(
            set(aco_context) & set(greedy_context)
        ),

        "aco_prediction": aco_prediction,

        "greedy_prediction": greedy_prediction,

        "aco_correct": aco_prediction == actual,

        "greedy_correct": greedy_prediction == actual,

        "prediction_agreement": (
            aco_prediction == greedy_prediction
        )
    })

aco_greedy_analysis = pd.DataFrame(
    aco_greedy_records
)

aco_greedy_summary = (
    aco_greedy_analysis.groupby(
        "identical_context"
    )
    .agg(
        companies=("query_id", "size"),
        aco_accuracy=("aco_correct", "mean"),
        greedy_accuracy=("greedy_correct", "mean"),
        prediction_agreement=("prediction_agreement", "mean"),
        mean_shared_peers=("shared_peers", "mean")
    )
    .reset_index()
)

display(aco_greedy_summary.round(4))

different_contexts = aco_greedy_analysis[
    ~aco_greedy_analysis["identical_context"]
]

print("\nDifferent-context companies:", len(different_contexts))

print(
    "ACO only correct:",
    (
        different_contexts["aco_correct"]
        & ~different_contexts["greedy_correct"]
    ).sum()
)

print(
    "Greedy only correct:",
    (
        different_contexts["greedy_correct"]
        & ~different_contexts["aco_correct"]
    ).sum()
)

aco_greedy_analysis.to_csv(
    REVISED_DIR / "aco_greedy_context_analysis.csv",
    index=False
)

print("\nPASS: ACO versus Greedy context analysis completed.")
