"""Original temporal Top-50 Euclidean retrieval.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 110; execution_count=116
from sklearn.metrics.pairwise import (
    euclidean_distances
)

retrieval_data = processed_splits[
    "original"
]["P2"]

retrieval_X_train = retrieval_data[
    "X_train"
]

retrieval_X_test = retrieval_data[
    "X_test"
]

retrieval_train_metadata = retrieval_data[
    "train_metadata"
].reset_index(drop=True)

retrieval_test_metadata = retrieval_data[
    "test_metadata"
].reset_index(drop=True)

distance_matrix = euclidean_distances(

    retrieval_X_test,

    retrieval_X_train
)

print(

    "Distance matrix shape:",

    distance_matrix.shape
)

assert distance_matrix.shape == (

    407,

    239
)

assert np.isfinite(
    distance_matrix
).all()

candidate_records = []

for query_index, query in (

    retrieval_test_metadata.iterrows()

):

    eligible_mask = (

        retrieval_train_metadata[
            "prediction_date"
        ].lt(query["prediction_date"])

        & retrieval_train_metadata[
            "outcome_date"
        ].lt(query["prediction_date"])

        & retrieval_train_metadata[
            "outcome_deadline"
        ].lt(query["prediction_date"])

        & retrieval_train_metadata[
            "company_id"
        ].ne(query["company_id"])
    )

    eligible_indices = np.flatnonzero(

        eligible_mask.to_numpy()
    )

    ordered_indices = eligible_indices[

        np.argsort(

            distance_matrix[
                query_index,
                eligible_indices
            ],

            kind="stable"
        )
    ]

    top_indices = ordered_indices[
        :CANDIDATE_K
    ]

    assert len(top_indices) == CANDIDATE_K

    for rank, peer_index in enumerate(

        top_indices,

        start=1
    ):

        peer = retrieval_train_metadata.iloc[
            peer_index
        ]

        distance = float(

            distance_matrix[
                query_index,
                peer_index
            ]
        )

        candidate_records.append({

            "query_id":
                query["company_id"],

            "query_prediction_date":
                query["prediction_date"],

            "candidate_id":
                peer["company_id"],

            "candidate_rank":
                rank,

            "candidate_label":
                int(peer["label"]),

            "candidate_prediction_date":
                peer["prediction_date"],

            "candidate_outcome_date":
                peer["outcome_date"],

            "candidate_outcome_deadline":
                peer["outcome_deadline"],

            "distance":
                distance,

            "similarity":
                1 / (1 + distance)
        })

candidates_df = pd.DataFrame(
    candidate_records
)

print(

    "\nTotal candidate records:",

    len(candidates_df)
)

display(

    candidates_df.head(10)
)


# Original notebook index 111; execution_count=117
candidate_diversity = (

    candidates_df.groupby("query_id")

    .agg(

        candidate_count=(
            "candidate_id",
            "size"
        ),

        success_candidates=(

            "candidate_label",

            lambda x: (x == 1).sum()
        ),

        failure_candidates=(

            "candidate_label",

            lambda x: (x == 0).sum()
        ),

        mean_distance=(
            "distance",
            "mean"
        ),

        minimum_distance=(
            "distance",
            "min"
        ),

        maximum_distance=(
            "distance",
            "max"
        )
    )

    .reset_index()
)

candidate_diversity["failure_fraction"] = (

    candidate_diversity["failure_candidates"]

    / candidate_diversity["candidate_count"]
)

candidate_diversity["both_classes_available"] = (

    candidate_diversity["success_candidates"].gt(0)

    & candidate_diversity["failure_candidates"].gt(0)
)

print("Candidate pool statistics:")

display(

    candidate_diversity.describe()
)

print(

    "\nQueries with both classes:",

    candidate_diversity[
        "both_classes_available"
    ].sum(),

    "/",

    len(candidate_diversity)
)

print(

    "Queries with no failed candidates:",

    candidate_diversity[
        "failure_candidates"
    ].eq(0).sum()
)

print(

    "Queries with fewer than five failed candidates:",

    candidate_diversity[
        "failure_candidates"
    ].lt(5).sum()
)

print(

    "Queries with at least five candidates of each class:",

    (

        candidate_diversity[
            "failure_candidates"
        ].ge(5)

        & candidate_diversity[
            "success_candidates"
        ].ge(5)

    ).sum()
)

print(

    "\nFailure candidate distribution:"
)

display(

    candidate_diversity[
        "failure_candidates"
    ].value_counts().sort_index()
)


# Original notebook index 112; execution_count=118
top10_candidates = candidates_df[

    candidates_df["candidate_rank"].le(
        CONTEXT_K
    )

].copy()

top10_diversity = (

    top10_candidates.groupby("query_id")

    .agg(

        success_top10=(

            "candidate_label",

            lambda x: (x == 1).sum()
        ),

        failure_top10=(

            "candidate_label",

            lambda x: (x == 0).sum()
        )
    )

    .reset_index()
)

retrieval_comparison = candidate_diversity.merge(

    top10_diversity,

    on="query_id",

    how="inner",

    validate="one_to_one"
)

retrieval_comparison["both_classes_top10"] = (

    retrieval_comparison["success_top10"].gt(0)

    & retrieval_comparison["failure_top10"].gt(0)
)

print("TOP-10 STANDARD RETRIEVAL")

print(

    "Queries containing both classes:",

    retrieval_comparison[
        "both_classes_top10"
    ].sum()
)

print(

    "Queries containing only successful peers:",

    retrieval_comparison[
        "failure_top10"
    ].eq(0).sum()
)

print(

    "Average failures per context:",

    retrieval_comparison[
        "failure_top10"
    ].mean()
)

print("\nTOP-50 CANDIDATE POOL")

print(

    "Queries containing both classes:",

    retrieval_comparison[
        "both_classes_available"
    ].sum()
)

print(

    "Average failures per candidate pool:",

    retrieval_comparison[
        "failure_candidates"
    ].mean()
)

print(

    "\nQueries where Top-50 offers contrastive evidence "
    "missing from Top-10:",

    (

        retrieval_comparison[
            "both_classes_available"
        ]

        & ~retrieval_comparison[
            "both_classes_top10"
        ]

    ).sum()
)


# Original notebook index 113; execution_count=119
RETRIEVAL_DIR = (

    PROJECT_DIR

    / "results/retrieval"
)

RETRIEVAL_DIR.mkdir(

    parents=True,

    exist_ok=True
)

assert candidates_df.groupby(

    "query_id"

).size().eq(CANDIDATE_K).all()

assert (

    candidates_df["candidate_outcome_date"]

    < candidates_df["query_prediction_date"]

).all()

assert (

    candidates_df["candidate_outcome_deadline"]

    < candidates_df["query_prediction_date"]

).all()

assert (

    candidates_df["query_id"]

    != candidates_df["candidate_id"]

).all()

candidates_df.to_csv(

    RETRIEVAL_DIR /

    "top50_candidates.csv",

    index=False
)

candidate_diversity.to_csv(

    RETRIEVAL_DIR /

    "candidate_diversity.csv",

    index=False
)

retrieval_comparison.to_csv(

    RETRIEVAL_DIR /

    "top10_vs_top50_diversity.csv",

    index=False
)

np.save(

    RETRIEVAL_DIR /

    "distance_matrix.npy",

    distance_matrix
)

print("PASS: Temporal candidate restrictions")

print("PASS: No self-retrieval")

print("PASS: 50 candidates per query")

print("\nCandidate retrieval artifacts saved.")
