"""Factorial retrieval/selection relevance experiment.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 280; execution_count=95
RETRIEVAL_EXPERIMENT_CONFIGS = {
    "R0_P0": {
        "retrieval_weight": 0.00,
        "relevance_weight": 0.00
    },
    "R0_P1": {
        "retrieval_weight": 0.00,
        "relevance_weight": 0.25
    },
    "R1_P0": {
        "retrieval_weight": 0.25,
        "relevance_weight": 0.00
    },
    "R1_P1": {
        "retrieval_weight": 0.25,
        "relevance_weight": 0.25
    }
}

display(
    pd.DataFrame(
        RETRIEVAL_EXPERIMENT_CONFIGS
    ).T
)

assert FITNESS_WEIGHTS == ORIGINAL_FITNESS_WEIGHTS

print("PASS: Retrieval configurations initialized.")


# Original notebook index 281; execution_count=96
predictive_retrieval_graphs = {}
retrieval_audit_records = []

for key in tqdm(primary_graphs):

    fold_name, query_id = key

    fold = development_processed[fold_name]

    train = fold["X_train"]

    train_metadata = fold["train_metadata"]

    query_index = np.flatnonzero(
        fold["validation_metadata"]["company_id"]
        .to_numpy() == query_id
    )[0]

    query = fold["X_validation"][query_index]

    differences = train - query

    standard_distance = np.sqrt(
        np.sum(differences**2, axis=1)
    )

    weighted_distance = np.sqrt(
        len(ORIGINAL_FEATURES)
        * np.sum(
            predictive_feature_weights[fold_name]
            * differences**2,
            axis=1
        )
    )

    standard_similarity = 1 / (
        1 + standard_distance
    )

    weighted_similarity = 1 / (
        1 + weighted_distance
    )

    retrieval_similarity = (
        0.75 * standard_similarity
        + 0.25 * weighted_similarity
    )

    indices = np.argsort(
        -retrieval_similarity,
        kind="stable"
    )[:CANDIDATE_K]

    candidates = train_metadata.iloc[indices]

    candidate_ids = candidates[
        "company_id"
    ].to_numpy()

    query_date = fold[
        "validation_metadata"
    ].iloc[query_index]["prediction_date"]

    assert (
        candidates["outcome_date"] < query_date
    ).all()

    distances = euclidean_distances(
        train[indices]
    )

    diversity = distances / (1 + distances)

    np.fill_diagonal(diversity, 0.0)

    quality = quality_lookup.loc[
        candidate_ids,
        [
            "funding_amount_coverage",
            "valid_age_indicator"
        ]
    ].mean(axis=1).to_numpy(dtype=float)

    graph = {
        "fold": fold_name,
        "fold_type": "primary",
        "query_id": query_id,
        "candidate_ids": candidate_ids,
        "labels": candidates[
            "label"
        ].to_numpy(dtype=int),
        "relevance": standard_similarity[indices],
        "predictive_relevance":
            weighted_similarity[indices],
        "quality": quality,
        "diversity": diversity
    }

    assert len(set(candidate_ids)) == 50
    assert graph["diversity"].shape == (50, 50)

    predictive_retrieval_graphs[key] = graph

    original_ids = set(
        primary_graphs[key]["candidate_ids"]
    )

    new_ids = set(candidate_ids)

    overlap = len(original_ids & new_ids)

    retrieval_audit_records.append({
        "fold": fold_name,
        "query_id": query_id,
        "candidate_overlap": overlap,
        "replaced_candidates": 50 - overlap,
        "original_failure_peers": int(
            (primary_graphs[key]["labels"] == 0).sum()
        ),
        "new_failure_peers": int(
            (graph["labels"] == 0).sum()
        )
    })

retrieval_audit_df = pd.DataFrame(
    retrieval_audit_records
)

assert len(predictive_retrieval_graphs) == 193

display(
    retrieval_audit_df.groupby("fold").agg(
        mean_overlap=("candidate_overlap", "mean"),
        mean_replacements=("replaced_candidates", "mean"),
        original_failures=("original_failure_peers", "mean"),
        revised_failures=("new_failure_peers", "mean")
    ).round(4)
)

retrieval_audit_df.to_csv(
    DEVELOPMENT_DIR / "predictive_retrieval_audit.csv",
    index=False
)

print("PASS: Alternative candidate pools constructed.")


# Original notebook index 282; execution_count=97
retrieval_comparison_records = []

# Reuse existing Euclidean retrieval experiments.

for old_name, new_name in [
    ("P0_Original", "R0_P0"),
    ("P1_Predictive25", "R0_P1")
]:

    reused = predictive_verification_df[
        predictive_verification_df[
            "configuration"
        ].eq(old_name)
    ].copy()

    reused["configuration"] = new_name

    retrieval_comparison_records.extend(
        reused.to_dict("records")
    )


# Evaluate the two revised retrieval configurations.

for config_name in [
    "R1_P0",
    "R1_P1"
]:

    relevance_weight = (
        RETRIEVAL_EXPERIMENT_CONFIGS[
            config_name
        ]["relevance_weight"]
    )

    for query_index, key in enumerate(
        tqdm(
            verification_keys,
            desc=config_name
        )
    ):

        original_graph = (
            predictive_retrieval_graphs[key]
        )

        modified_graph = build_predictive_graph(
            original_graph,
            relevance_weight
        )

        prior = development_priors[key[0]]

        greedy = development_greedy(
            modified_graph
        )

        for seed in PREDICTIVE_VERIFICATION_SEEDS:

            aco = run_development_aco(
                modified_graph,
                FROZEN_SEARCH_CONFIG,
                seed=seed + query_index
            )

            for method, result in [
                ("ACO", aco),
                ("Greedy", greedy)
            ]:

                selected = result["selected"]

                prediction, score = (
                    development_context_prediction(
                        original_graph,
                        selected,
                        prior,
                        prior_adjusted=False
                    )
                )

                retrieval_comparison_records.append({

                    "configuration": config_name,

                    "fold": key[0],

                    "query_id": key[1],

                    "method": method,

                    "seed": seed,

                    "actual_label": int(
                        label_lookup.loc[key[1]]
                    ),

                    "prediction": prediction,

                    "success_score": score,

                    "objective_fitness":
                        result["fitness"],

                    "original_fitness":
                        development_context_fitness(
                            original_graph,
                            selected
                        ),

                    "failure_peers": int(
                        (
                            original_graph["labels"][
                                selected
                            ] == 0
                        ).sum()
                    ),

                    "selected_candidates": json.dumps(
                        original_graph["candidate_ids"][
                            selected
                        ].tolist()
                    )
                })

    pd.DataFrame(
        retrieval_comparison_records
    ).to_csv(
        DEVELOPMENT_DIR /
        "retrieval_comparison_results.csv",
        index=False
    )


retrieval_comparison_df = pd.DataFrame(
    retrieval_comparison_records
)

assert len(retrieval_comparison_df) == (
    4 * 153 * 3 * 2
)

assert not retrieval_comparison_df.duplicated([
    "configuration",
    "fold",
    "query_id",
    "method",
    "seed"
]).any()

print("Total records:", len(retrieval_comparison_df))

print("New ACO runs:", 918)

print("PASS: Retrieval comparison completed.")


# Original notebook index 283; execution_count=98
retrieval_metric_records = []

for group_key, group in (
    retrieval_comparison_df.groupby([
        "configuration",
        "method",
        "seed"
    ])
):

    configuration, method, seed = group_key

    assert len(group) == 153

    assert group["query_id"].is_unique

    metrics = evaluate_predictions(
        group["actual_label"],
        group["prediction"],
        group["success_score"]
    )

    retrieval_metric_records.append({
        "configuration": configuration,
        "method": method,
        "seed": seed,
        "mean_failure_peers":
            group["failure_peers"].mean(),
        **metrics
    })

retrieval_seed_metrics = pd.DataFrame(
    retrieval_metric_records
)

retrieval_summary = (
    retrieval_seed_metrics.groupby([
        "configuration",
        "method"
    ])
    .agg(
        mean_macro_f1=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        mean_accuracy=("accuracy", "mean"),
        mean_balanced_accuracy=(
            "balanced_accuracy", "mean"
        ),
        mean_roc_auc=("roc_auc", "mean"),
        failure_recall=("failure_recall", "mean"),
        success_recall=("success_recall", "mean"),
        mean_mcc=("mcc", "mean"),
        mean_failure_peers=(
            "mean_failure_peers", "mean"
        )
    )
    .reset_index()
    .sort_values(
        "mean_macro_f1",
        ascending=False
    )
)

display(retrieval_summary.round(4))

retrieval_summary.to_csv(
    DEVELOPMENT_DIR /
    "retrieval_predictive_summary.csv",
    index=False
)

print("PASS: Retrieval effectiveness evaluated.")
