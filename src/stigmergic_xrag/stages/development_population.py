"""Temporal development feasibility, expanded eligibility and fold-specific candidate construction.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 205; execution_count=19
DEVELOPMENT_DIR = PROJECT_DIR / "results/development"

DEVELOPMENT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

historical_ids = set(
    retrieval_train_metadata["company_id"]
)

development_pool = original_df[
    original_df["company_id"].isin(
        historical_ids
    )
].copy()

date_columns = [
    "prediction_date",
    "outcome_date",
    "outcome_deadline"
]

for column in date_columns:

    development_pool[column] = pd.to_datetime(
        development_pool[column],
        errors="raise"
    )

development_pool = development_pool.sort_values(
    "prediction_date"
).reset_index(drop=True)

assert len(development_pool) == 239

assert development_pool["company_id"].is_unique

assert (
    development_pool["outcome_deadline"]
    < pd.Timestamp("2010-01-01")
).all()

print("Historical development population:",
      len(development_pool))

print("\nOutcome distribution:")

display(
    development_pool["label"].value_counts()
)

print(
    "\nEarliest prediction date:",
    development_pool["prediction_date"].min()
)

print(
    "Latest prediction date:",
    development_pool["prediction_date"].max()
)

print("\nPASS: Historical development population restored.")


# Original notebook index 206; execution_count=20
annual_availability_records = []

prediction_years = sorted(
    development_pool["prediction_date"]
    .dt.year.unique()
)

for year in prediction_years:

    validation_start = pd.Timestamp(
        year=int(year),
        month=1,
        day=1
    )

    validation_end = pd.Timestamp(
        year=int(year) + 1,
        month=1,
        day=1
    )

    historical_train = development_pool[
        development_pool["outcome_deadline"]
        < validation_start
    ]

    validation_data = development_pool[
        (
            development_pool["prediction_date"]
            >= validation_start
        )
        &
        (
            development_pool["prediction_date"]
            < validation_end
        )
    ]

    annual_availability_records.append({

        "validation_year": int(year),

        "historical_train_companies":
            len(historical_train),

        "historical_failures":
            int(
                historical_train["label"].eq(0).sum()
            ),

        "historical_successes":
            int(
                historical_train["label"].eq(1).sum()
            ),

        "validation_companies":
            len(validation_data),

        "validation_failures":
            int(
                validation_data["label"].eq(0).sum()
            ),

        "validation_successes":
            int(
                validation_data["label"].eq(1).sum()
            ),

        "supports_top50":
            len(historical_train) >= CANDIDATE_K,

        "historical_both_classes":
            historical_train["label"].nunique() == 2
    })

annual_availability_df = pd.DataFrame(
    annual_availability_records
)

display(annual_availability_df)

annual_availability_df.to_csv(
    DEVELOPMENT_DIR / "annual_availability.csv",
    index=False
)


# Original notebook index 207; execution_count=21
development_folds = {}

fold_records = []

eligible_years = annual_availability_df.loc[

    annual_availability_df["supports_top50"]

    & annual_availability_df["historical_both_classes"]

    & annual_availability_df[
        "validation_companies"
    ].gt(0),

    "validation_year"
].tolist()

for year in eligible_years:

    start = pd.Timestamp(f"{year}-01-01")

    end = pd.Timestamp(f"{year + 1}-01-01")

    fold_train = development_pool[
        development_pool["outcome_deadline"] < start
    ].copy()

    fold_validation = development_pool[
        (
            development_pool["prediction_date"] >= start
        )
        &
        (
            development_pool["prediction_date"] < end
        )
    ].copy()

    train_ids_fold = set(
        fold_train["company_id"]
    )

    validation_ids_fold = set(
        fold_validation["company_id"]
    )

    assert train_ids_fold.isdisjoint(
        validation_ids_fold
    )

    assert len(fold_train) >= CANDIDATE_K

    assert fold_train["label"].nunique() == 2

    assert (
        fold_train["outcome_deadline"].max()
        < fold_validation["prediction_date"].min()
    )

    fold_name = f"Fold_{year}"

    development_folds[fold_name] = {
        "train": fold_train,
        "validation": fold_validation
    }

    for role, data in [
        ("train", fold_train),
        ("validation", fold_validation)
    ]:

        for company_id in data["company_id"]:

            fold_records.append({
                "fold": fold_name,
                "company_id": company_id,
                "role": role
            })


development_fold_manifest = pd.DataFrame(
    fold_records,
    columns=["fold", "company_id", "role"]
)

development_fold_manifest.to_csv(
    DEVELOPMENT_DIR / "development_fold_manifest.csv",
    index=False
)

print("Feasible chronological folds:",
      len(development_folds))

total_validation_companies = 0

for name, fold in development_folds.items():

    validation_count = len(fold["validation"])

    total_validation_companies += validation_count

    print(
        name,
        "| Train:", len(fold["train"]),
        "| Validation:", validation_count,
        "| Train failures:",
        fold["train"]["label"].eq(0).sum(),
        "| Validation failures:",
        fold["validation"]["label"].eq(0).sum()
    )

print(
    "\nTotal development validation companies:",
    total_validation_companies
)

if development_folds:

    pooled_validation = pd.concat(
        [
            fold["validation"]
            for fold in development_folds.values()
        ],
        ignore_index=True
    )

    print("\nDevelopment outcome distribution:")

    display(
        pooled_validation["label"].value_counts()
    )

    print("\nPASS: Chronological separation verified.")

else:

    print(
        "\nWARNING: Insufficient historical data "
        "for the proposed Top-50 development folds."
    )


# Original notebook index 208; execution_count=23
#cell 192

expanded_pool = original_df.copy()

for column in [
    "prediction_date",
    "outcome_date",
    "outcome_deadline"
]:

    expanded_pool[column] = pd.to_datetime(
        expanded_pool[column],
        errors="raise"
    )

expanded_pool["prediction_year"] = (
    expanded_pool["prediction_date"].dt.year
)

expanded_pool["outcome_year"] = (
    expanded_pool["outcome_date"].dt.year
)

expanded_pool["outcome_duration_days"] = (
    expanded_pool["outcome_date"]
    - expanded_pool["prediction_date"]
).dt.days

assert len(expanded_pool) == 1654

assert expanded_pool["company_id"].is_unique

annual_population = (
    expanded_pool.groupby("prediction_year")
    .agg(
        companies=("company_id", "size"),

        failures=(
            "label",
            lambda x: x.eq(0).sum()
        ),

        successes=(
            "label",
            lambda x: x.eq(1).sum()
        )
    )
    .reset_index()
)

display(annual_population)

print("Total companies:", len(expanded_pool))

print(
    "Previously excluded companies:",
    len(expanded_pool) - 239 - 407
)

annual_population.to_csv(
    DEVELOPMENT_DIR / "expanded_population_audit.csv",
    index=False
)


# Original notebook index 209; execution_count=24
eligibility_records = []

for year in range(2004, 2011):

    cutoff = pd.Timestamp(f"{year}-01-01")

    next_year = pd.Timestamp(f"{year + 1}-01-01")

    validation = expanded_pool[
        expanded_pool["prediction_date"].ge(cutoff)
        &
        expanded_pool["prediction_date"].lt(next_year)
    ]

    strict_history = expanded_pool[
        expanded_pool["outcome_deadline"].lt(cutoff)
        &
        expanded_pool["prediction_date"].lt(cutoff)
    ]

    observed_history = expanded_pool[
        expanded_pool["outcome_date"].lt(cutoff)
        &
        expanded_pool["prediction_date"].lt(cutoff)
    ]

    eligibility_records.append({

        "year": year,

        "strict_history": len(strict_history),

        "strict_failures": int(
            strict_history["label"].eq(0).sum()
        ),

        "observed_history": len(observed_history),

        "observed_failures": int(
            observed_history["label"].eq(0).sum()
        ),

        "observed_successes": int(
            observed_history["label"].eq(1).sum()
        ),

        "additional_peers": (
            len(observed_history)
            - len(strict_history)
        ),

        "validation_companies": len(validation),

        "validation_failures": int(
            validation["label"].eq(0).sum()
        )
    })

eligibility_audit = pd.DataFrame(
    eligibility_records
)

display(eligibility_audit)

eligibility_audit.to_csv(
    DEVELOPMENT_DIR / "historical_eligibility_audit.csv",
    index=False
)


# Original notebook index 210; execution_count=25
ORIGINAL_TEST_START = pd.Timestamp("2010-01-01")

expanded_development_pool = expanded_pool[

    expanded_pool["prediction_date"].lt(
        ORIGINAL_TEST_START
    )

    &

    expanded_pool["outcome_date"].lt(
        ORIGINAL_TEST_START
    )

].copy()

additional_development = expanded_development_pool[

    ~expanded_development_pool["company_id"].isin(
        historical_ids
    )

].copy()

assert set(
    expanded_development_pool["company_id"]
).isdisjoint(
    set(
        expanded_pool.loc[
            expanded_pool["prediction_year"].eq(2010),
            "company_id"
        ]
    )
)

print(
    "Original development population:",
    len(development_pool)
)

print(
    "Potential expanded development population:",
    len(expanded_development_pool)
)

print(
    "Additional development companies:",
    len(additional_development)
)

print("\nExpanded outcome distribution:")

display(
    expanded_development_pool["label"].value_counts()
)

print("\nAdditional companies by year and outcome:")

display(
    pd.crosstab(
        additional_development["prediction_year"],
        additional_development["label"]
    )
)


# Original notebook index 211; execution_count=26
expanded_fold_audit = []

for year in range(2005, 2010):

    start = pd.Timestamp(f"{year}-01-01")

    end = pd.Timestamp(f"{year + 1}-01-01")

    train = expanded_development_pool[
        expanded_development_pool["outcome_date"].lt(
            start
        )
        &
        expanded_development_pool["prediction_date"].lt(
            start
        )
    ]

    validation = expanded_development_pool[
        expanded_development_pool["prediction_date"].ge(
            start
        )
        &
        expanded_development_pool["prediction_date"].lt(
            end
        )
    ]

    expanded_fold_audit.append({

        "year": year,

        "train_companies": len(train),

        "train_failures": int(
            train["label"].eq(0).sum()
        ),

        "train_successes": int(
            train["label"].eq(1).sum()
        ),

        "validation_companies": len(validation),

        "validation_failures": int(
            validation["label"].eq(0).sum()
        ),

        "validation_successes": int(
            validation["label"].eq(1).sum()
        ),

        "supports_top50": len(train) >= 50,

        "both_training_classes":
            train["label"].nunique() == 2,

        "both_validation_classes":
            validation["label"].nunique() == 2
    })

expanded_fold_audit_df = pd.DataFrame(
    expanded_fold_audit
)

display(expanded_fold_audit_df)

expanded_fold_audit_df.to_csv(
    DEVELOPMENT_DIR / "expanded_fold_audit.csv",
    index=False
)


# Original notebook index 213; execution_count=27
#cell 196

PRIMARY_DEV_YEARS = [2008, 2009]
SENSITIVITY_DEV_YEARS = [2007]

DEV_CONFIG = {
    "historical_eligibility": "observed_outcome_date",
    "primary_years": PRIMARY_DEV_YEARS,
    "sensitivity_years": SENSITIVITY_DEV_YEARS,
    "development_cutoff": "2010-01-01",
    "feature_set": "original",
    "preprocessing": "P2",
    "candidate_k": 50,
    "context_k": 10,
    "random_seed": 42,
    "primary_prediction_metric": "macro_f1",
    "original_test_population": 407
}

with open(
    DEVELOPMENT_DIR / "development_config.json",
    "w"
) as file:

    json.dump(
        DEV_CONFIG,
        file,
        indent=4
    )

print(json.dumps(DEV_CONFIG, indent=4))
print("\nPASS: Development configuration frozen.")


# Original notebook index 214; execution_count=28
development_folds = {}

all_development_years = (
    SENSITIVITY_DEV_YEARS
    + PRIMARY_DEV_YEARS
)

original_test_ids = set(
    expanded_pool.loc[
        expanded_pool["prediction_year"].eq(2010),
        "company_id"
    ]
)

fold_manifest_records = []

for year in all_development_years:

    start = pd.Timestamp(f"{year}-01-01")
    end = pd.Timestamp(f"{year + 1}-01-01")

    fold_train = expanded_development_pool[
        expanded_development_pool["outcome_date"].lt(start)
        &
        expanded_development_pool["prediction_date"].lt(start)
    ].copy()

    fold_validation = expanded_development_pool[
        expanded_development_pool["prediction_date"].ge(start)
        &
        expanded_development_pool["prediction_date"].lt(end)
    ].copy()

    fold_train = fold_train.sort_values(
        ["prediction_date", "company_id"]
    ).reset_index(drop=True)

    fold_validation = fold_validation.sort_values(
        ["prediction_date", "company_id"]
    ).reset_index(drop=True)

    train_ids_fold = set(fold_train["company_id"])

    validation_ids_fold = set(
        fold_validation["company_id"]
    )

    assert train_ids_fold.isdisjoint(
        validation_ids_fold
    )

    assert train_ids_fold.isdisjoint(
        original_test_ids
    )

    assert validation_ids_fold.isdisjoint(
        original_test_ids
    )

    assert len(fold_train) >= CANDIDATE_K

    assert fold_train["label"].nunique() == 2

    assert fold_validation["label"].nunique() == 2

    assert (
        fold_train["outcome_date"].max()
        < fold_validation["prediction_date"].min()
    )

    fold_name = f"Fold_{year}"

    fold_type = (
        "primary"
        if year in PRIMARY_DEV_YEARS
        else "sensitivity"
    )

    development_folds[fold_name] = {
        "train": fold_train,
        "validation": fold_validation,
        "year": year,
        "fold_type": fold_type
    }

    for role, data in [
        ("train", fold_train),
        ("validation", fold_validation)
    ]:

        for company_id in data["company_id"]:

            fold_manifest_records.append({
                "fold": fold_name,
                "fold_type": fold_type,
                "company_id": company_id,
                "role": role
            })

    print(
        fold_name,
        "| Type:", fold_type,
        "| Train:", len(fold_train),
        "| Validation:", len(fold_validation)
    )


development_fold_manifest = pd.DataFrame(
    fold_manifest_records
)

development_fold_manifest.to_csv(
    DEVELOPMENT_DIR / "expanded_fold_manifest.csv",
    index=False
)

print("\nPASS: All chronological folds constructed.")
print("PASS: Original test companies excluded.")


# Original notebook index 215; execution_count=29
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

development_processed = {}

for fold_name, fold in development_folds.items():

    train_raw = fold["train"][
        ORIGINAL_FEATURES
    ].to_numpy(dtype=float)

    validation_raw = fold["validation"][
        ORIGINAL_FEATURES
    ].to_numpy(dtype=float)

    assert not np.isinf(train_raw).any()
    assert not np.isinf(validation_raw).any()

    assert np.all(
        train_raw[~np.isnan(train_raw)] >= 0
    )

    assert np.all(
        validation_raw[~np.isnan(validation_raw)] >= 0
    )

    assert not np.isnan(train_raw).all(axis=0).any(), (
        f"Entirely missing training feature in {fold_name}"
    )

    train_log = np.log1p(train_raw)

    validation_log = np.log1p(validation_raw)

    # Fit only on historical training data.

    imputer = SimpleImputer(
        strategy="median"
    )

    train_imputed = imputer.fit_transform(
        train_log
    )

    validation_imputed = imputer.transform(
        validation_log
    )

    scaler = MinMaxScaler()

    X_train_dev = scaler.fit_transform(
        train_imputed
    )

    X_validation_dev = scaler.transform(
        validation_imputed
    )

    assert X_train_dev.shape[1] == 8

    assert X_validation_dev.shape[1] == 8

    assert np.isfinite(X_train_dev).all()

    assert np.isfinite(X_validation_dev).all()

    development_processed[fold_name] = {

        "X_train": X_train_dev,

        "X_validation": X_validation_dev,

        "y_train": fold["train"][
            "label"
        ].to_numpy(dtype=int),

        "y_validation": fold["validation"][
            "label"
        ].to_numpy(dtype=int),

        "train_metadata": fold["train"],

        "validation_metadata": fold["validation"],

        "imputer": imputer,

        "scaler": scaler,

        "fold_type": fold["fold_type"]
    }

    print(
        fold_name,
        "| Train:", X_train_dev.shape,
        "| Validation:", X_validation_dev.shape
    )

print("\nPASS: Fold-specific preprocessing completed.")


# Original notebook index 216; execution_count=30
from sklearn.metrics.pairwise import euclidean_distances

development_candidate_records = []

for fold_name, fold in development_processed.items():

    distances = euclidean_distances(
        fold["X_validation"],
        fold["X_train"]
    )

    train_metadata = fold["train_metadata"]

    validation_metadata = fold[
        "validation_metadata"
    ]

    for query_index in range(
        len(validation_metadata)
    ):

        query = validation_metadata.iloc[
            query_index
        ]

        nearest_indices = np.argsort(
            distances[query_index],
            kind="stable"
        )[:CANDIDATE_K]

        for rank, candidate_index in enumerate(
            nearest_indices,
            start=1
        ):

            candidate = train_metadata.iloc[
                candidate_index
            ]

            distance = float(
                distances[
                    query_index,
                    candidate_index
                ]
            )

            assert (
                candidate["outcome_date"]
                < query["prediction_date"]
            )

            development_candidate_records.append({

                "fold": fold_name,

                "fold_type": fold["fold_type"],

                "query_id": query["company_id"],

                "query_prediction_date":
                    query["prediction_date"],

                "candidate_id":
                    candidate["company_id"],

                "candidate_rank": rank,

                "candidate_label":
                    int(candidate["label"]),

                "candidate_outcome_date":
                    candidate["outcome_date"],

                "distance": distance,

                "similarity": 1 / (1 + distance)
            })


development_candidates = pd.DataFrame(
    development_candidate_records
)

assert len(development_candidates) == 391 * 50

assert not development_candidates.duplicated(
    ["fold", "query_id", "candidate_id"]
).any()

assert development_candidates.groupby(
    ["fold", "query_id"]
).size().eq(50).all()

development_candidates.to_csv(
    DEVELOPMENT_DIR / "development_top50_candidates.csv",
    index=False
)

print(
    "Development queries:",
    development_candidates["query_id"].nunique()
)

print(
    "Candidate records:",
    len(development_candidates)
)

print("\nPASS: Development candidate retrieval completed.")


# Original notebook index 217; execution_count=31
development_candidate_audit = (
    development_candidates.groupby(
        ["fold", "fold_type", "query_id"]
    )
    .agg(
        candidates=("candidate_id", "size"),

        failure_peers=(
            "candidate_label",
            lambda x: x.eq(0).sum()
        ),

        success_peers=(
            "candidate_label",
            lambda x: x.eq(1).sum()
        ),

        mean_similarity=(
            "similarity",
            "mean"
        )
    )
    .reset_index()
)

development_candidate_audit["both_classes"] = (
    development_candidate_audit["failure_peers"].gt(0)
    &
    development_candidate_audit["success_peers"].gt(0)
)

development_candidate_audit["supports_balanced_context"] = (
    development_candidate_audit["failure_peers"].ge(5)
    &
    development_candidate_audit["success_peers"].ge(5)
)

development_diversity_summary = (
    development_candidate_audit.groupby(
        ["fold", "fold_type"]
    )
    .agg(
        queries=("query_id", "size"),

        mean_failure_peers=("failure_peers", "mean"),

        min_failure_peers=("failure_peers", "min"),

        max_failure_peers=("failure_peers", "max"),

        mean_similarity=("mean_similarity", "mean"),

        both_classes_rate=("both_classes", "mean"),

        balanced_context_rate=(
            "supports_balanced_context",
            "mean"
        )
    )
    .reset_index()
)

display(
    development_diversity_summary.round(4)
)

development_candidate_audit.to_csv(
    DEVELOPMENT_DIR / "development_candidate_audit.csv",
    index=False
)

development_diversity_summary.to_csv(
    DEVELOPMENT_DIR / "development_diversity_summary.csv",
    index=False
)

print("\nPASS: Candidate diversity audit completed.")


# Original notebook index 219; execution_count=33
#cell 201

import time

from tqdm.auto import tqdm

FITNESS_WEIGHTS = {
    "relevance": 0.40,
    "diversity": 0.20,
    "quality": 0.15,
    "contrastive": 0.25
}

ACO_CONFIG = {
    "n_ants": 15,
    "n_iterations": 20,
    "alpha": 1.0,
    "beta": 2.0,
    "evaporation": 0.20,
    "deposit": 1.0,
    "elite_ants": 3,
    "tau_min": 0.05,
    "tau_max": 5.0,
    "context_k": 10,
    "seed": 42
}

quality_df = pd.read_csv(
    FEATURE_DIR / "feature_quality_indicators.csv"
)

quality_lookup = quality_df.set_index(
    "company_id"
)

assert quality_lookup.index.is_unique

assert np.isclose(
    sum(FITNESS_WEIGHTS.values()), 1.0
)

print("ACO configuration restored.")
print(json.dumps(ACO_CONFIG, indent=4))

print("\nFitness weights:")
print(json.dumps(FITNESS_WEIGHTS, indent=4))


# Original notebook index 220; execution_count=35
development_graphs = {}

for (fold_name, query_id), group in tqdm(
    development_candidates.groupby(
        ["fold", "query_id"]
    ),
    total=391
):

    group = group.sort_values(
        "candidate_rank"
    ).reset_index(drop=True)

    fold = development_processed[fold_name]

    train_metadata = fold["train_metadata"]

    index_lookup = {
        company_id: index

        for index, company_id in enumerate(
            train_metadata["company_id"]
        )
    }

    candidate_ids = group[
        "candidate_id"
    ].tolist()

    candidate_indices = [
        index_lookup[candidate_id]

        for candidate_id in candidate_ids
    ]

    candidate_features = fold["X_train"][
        candidate_indices
    ]

    pairwise_distances = euclidean_distances(
        candidate_features
    )

    diversity_matrix = (
        pairwise_distances
        / (1 + pairwise_distances)
    )

    np.fill_diagonal(
        diversity_matrix,
        0.0
    )

    quality_values = quality_lookup.loc[
        candidate_ids,
        [
            "funding_amount_coverage",
            "valid_age_indicator"
        ]
    ].mean(axis=1).to_numpy(dtype=float)

    graph = {
        "fold": fold_name,

        "fold_type":
            group["fold_type"].iloc[0],

        "query_id": query_id,

        "candidate_ids":
            np.array(candidate_ids),

        "labels":
            group["candidate_label"]
            .to_numpy(dtype=int),

        "relevance":
            group["similarity"]
            .to_numpy(dtype=float),

        "quality":
            quality_values,

        "diversity":
            diversity_matrix
    }

    assert len(graph["candidate_ids"]) == 50

    assert graph["diversity"].shape == (50, 50)

    for key in [
        "relevance",
        "quality",
        "diversity"
    ]:

        assert np.isfinite(graph[key]).all()

        assert (
            (graph[key] >= 0)
            & (graph[key] <= 1)
        ).all()

    development_graphs[
        (fold_name, query_id)
    ] = graph


primary_graphs = {
    key: graph

    for key, graph in development_graphs.items()

    if graph["fold_type"] == "primary"
}

sensitivity_graphs = {
    key: graph

    for key, graph in development_graphs.items()

    if graph["fold_type"] == "sensitivity"
}

assert len(development_graphs) == 391

assert len(primary_graphs) == 193

assert len(sensitivity_graphs) == 198

print("Total development graphs:",
      len(development_graphs))

print("Primary graphs:",
      len(primary_graphs))

print("Sensitivity graphs:",
      len(sensitivity_graphs))

print("\nPASS: Development candidate graphs constructed.")
