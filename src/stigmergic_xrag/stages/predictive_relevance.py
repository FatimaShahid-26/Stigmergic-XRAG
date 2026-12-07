"""Training-derived predictive relevance, screening and verification.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 268; execution_count=85
from sklearn.linear_model import LogisticRegression

predictive_models = {}
predictive_feature_weights = {}
feature_importance_records = []

for fold_name, fold in development_processed.items():

    model = LogisticRegression(
        class_weight="balanced",
        C=1.0,
        max_iter=2000,
        random_state=SEED
    )

    # Historical training data only
    model.fit(
        fold["X_train"],
        fold["y_train"]
    )

    coefficients = model.coef_[0]
    importance = np.abs(coefficients)

    assert importance.sum() > 0

    normalized = (
        importance / importance.sum()
    )

    # Retain a 20% uniform contribution
    # to prevent features from being ignored.
    weights = (
        0.80 * normalized
        + 0.20 / len(ORIGINAL_FEATURES)
    )

    assert np.isclose(weights.sum(), 1.0)

    predictive_models[fold_name] = model
    predictive_feature_weights[fold_name] = weights

    for feature, coefficient, weight in zip(
        ORIGINAL_FEATURES,
        coefficients,
        weights
    ):

        feature_importance_records.append({
            "fold": fold_name,
            "feature": feature,
            "coefficient": coefficient,
            "predictive_weight": weight
        })

feature_importance_df = pd.DataFrame(
    feature_importance_records
)

display(
    feature_importance_df.pivot(
        index="feature",
        columns="fold",
        values="predictive_weight"
    ).round(4)
)

feature_importance_df.to_csv(
    DEVELOPMENT_DIR /
    "predictive_feature_importance.csv",
    index=False
)

print("\nPASS: Training-derived weights calculated.")


# Original notebook index 269; execution_count=86
predictive_relevance_graphs = {}

for key, graph in tqdm(primary_graphs.items()):

    fold_name, query_id = key

    fold = development_processed[fold_name]

    train_lookup = {
        company_id: i
        for i, company_id in enumerate(
            fold["train_metadata"]["company_id"]
        )
    }

    validation_lookup = {
        company_id: i
        for i, company_id in enumerate(
            fold["validation_metadata"]["company_id"]
        )
    }

    query_features = fold["X_validation"][
        validation_lookup[query_id]
    ]

    candidate_indices = [
        train_lookup[candidate_id]
        for candidate_id in graph["candidate_ids"]
    ]

    candidate_features = fold["X_train"][
        candidate_indices
    ]

    weights = predictive_feature_weights[
        fold_name
    ]

    differences = (
        candidate_features - query_features
    )

    # Multiplication by feature count ensures
    # uniform weights recover Euclidean distance.
    weighted_distances = np.sqrt(
        len(ORIGINAL_FEATURES)
        * np.sum(
            weights * differences**2,
            axis=1
        )
    )

    predictive_relevance = (
        1 / (1 + weighted_distances)
    )

    new_graph = graph.copy()

    new_graph["predictive_relevance"] = (
        predictive_relevance
    )

    assert np.isfinite(
        predictive_relevance
    ).all()

    assert len(predictive_relevance) == 50

    predictive_relevance_graphs[key] = new_graph

assert len(predictive_relevance_graphs) == 193

print(
    "Predictive relevance graphs:",
    len(predictive_relevance_graphs)
)

print("\nPASS: Predictive relevance constructed.")


# Original notebook index 270; execution_count=87
PREDICTIVE_RELEVANCE_CONFIGS = {
    "P0_Original": 0.00,
    "P1_Predictive25": 0.25,
    "P2_Predictive50": 0.50,
    "P3_Predictive100": 1.00
}


# Definition centralized in development_algorithms.py.


assert FITNESS_WEIGHTS == ORIGINAL_FITNESS_WEIGHTS

print("Fitness weights unchanged.")
print("ACO hyperparameters unchanged.")
print("Candidate population unchanged.")

print("\nPredictive relevance configurations:")

print(
    json.dumps(
        PREDICTIVE_RELEVANCE_CONFIGS,
        indent=4
    )
)


# Original notebook index 271; execution_count=88
predictive_relevance_records = []

total_runs = (
    len(PREDICTIVE_RELEVANCE_CONFIGS)
    * len(screening_keys)
    * len(SCREENING_SEEDS)
)

with tqdm(total=total_runs) as progress:

    for config_name, weight in (
        PREDICTIVE_RELEVANCE_CONFIGS.items()
    ):

        for query_index, key in enumerate(
            screening_keys
        ):

            original_graph = (
                predictive_relevance_graphs[key]
            )

            modified_graph = build_predictive_graph(
                original_graph,
                weight
            )

            prior = development_priors[key[0]]

            greedy = development_greedy(
                modified_graph
            )

            for seed in SCREENING_SEEDS:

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

                    predictive_relevance_records.append({

                        "configuration": config_name,

                        "predictive_weight": weight,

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

                progress.update(1)

    predictive_relevance_df = pd.DataFrame(
        predictive_relevance_records
    )

predictive_relevance_df.to_csv(
    DEVELOPMENT_DIR /
    "predictive_relevance_results.csv",
    index=False
)

assert len(predictive_relevance_df) == 960

assert not predictive_relevance_df.duplicated([
    "configuration",
    "fold",
    "query_id",
    "method",
    "seed"
]).any()

print("Completed records:",
      len(predictive_relevance_df))

print("\nPASS: Predictive relevance evaluated.")


# Original notebook index 272; execution_count=89
predictive_metric_records = []

for group_key, group in (
    predictive_relevance_df.groupby([
        "configuration",
        "method",
        "seed"
    ])
):

    configuration, method, seed = group_key

    assert len(group) == 40

    assert group["query_id"].is_unique

    metrics = evaluate_predictions(
        group["actual_label"],
        group["prediction"],
        group["success_score"]
    )

    predictive_metric_records.append({

        "configuration": configuration,

        "method": method,

        "seed": seed,

        "mean_failure_peers":
            group["failure_peers"].mean(),

        **metrics
    })

predictive_seed_metrics = pd.DataFrame(
    predictive_metric_records
)

predictive_relevance_summary = (
    predictive_seed_metrics.groupby([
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

display(
    predictive_relevance_summary.round(4)
)

predictive_relevance_summary.to_csv(
    DEVELOPMENT_DIR /
    "predictive_relevance_summary.csv",
    index=False
)

print("\nPASS: Predictive relevance comparison completed.")


# Original notebook index 273; execution_count=90
global_model_records = []

for fold_name, query_id in screening_keys:

    fold = development_processed[fold_name]

    model = predictive_models[fold_name]

    query_index = np.flatnonzero(
        fold["validation_metadata"]["company_id"]
        .to_numpy() == query_id
    )[0]

    features = fold["X_validation"][
        query_index:query_index + 1
    ]

    prediction = int(
        model.predict(features)[0]
    )

    probability = float(
        model.predict_proba(features)[0, 1]
    )

    global_model_records.append({

        "fold": fold_name,

        "query_id": query_id,

        "actual_label":
            int(label_lookup.loc[query_id]),

        "prediction": prediction,

        "success_score": probability
    })

development_ml_predictions = pd.DataFrame(
    global_model_records
)

ml_metrics = evaluate_predictions(
    development_ml_predictions["actual_label"],
    development_ml_predictions["prediction"],
    development_ml_predictions["success_score"]
)

print("Weighted Logistic Regression baseline:")

display(
    pd.DataFrame([ml_metrics])[
        [
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "failure_recall",
            "success_recall",
            "roc_auc",
            "mcc"
        ]
    ].round(4)
)

development_ml_predictions.to_csv(
    DEVELOPMENT_DIR /
    "screening_ml_predictions.csv",
    index=False
)


# Original notebook index 275; execution_count=91
SHORTLISTED_RELEVANCE_CONFIGS = {
    "P0_Original": 0.00,
    "P1_Predictive25": 0.25
}

PREDICTIVE_VERIFICATION_SEEDS = [
    789, 2026, 31415
]

assert len(verification_keys) == 153

assert set(verification_keys).isdisjoint(
    set(screening_keys)
)

assert FITNESS_WEIGHTS == ORIGINAL_FITNESS_WEIGHTS

print("Verification queries:", len(verification_keys))

print("Shortlisted configurations:")

print(json.dumps(
    SHORTLISTED_RELEVANCE_CONFIGS,
    indent=4
))

print(
    "Planned ACO runs:",
    len(verification_keys)
    * len(SHORTLISTED_RELEVANCE_CONFIGS)
    * len(PREDICTIVE_VERIFICATION_SEEDS)
)

print("\nPASS: Predictive verification initialized.")


# Original notebook index 276; execution_count=92
predictive_verification_records = []

total_runs = (
    len(SHORTLISTED_RELEVANCE_CONFIGS)
    * len(verification_keys)
    * len(PREDICTIVE_VERIFICATION_SEEDS)
)

start_time = time.perf_counter()

with tqdm(total=total_runs) as progress:

    for config_name, weight in (
        SHORTLISTED_RELEVANCE_CONFIGS.items()
    ):

        for query_index, key in enumerate(
            verification_keys
        ):

            original_graph = (
                predictive_relevance_graphs[key]
            )

            modified_graph = build_predictive_graph(
                original_graph,
                weight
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

                    predictive_verification_records.append({

                        "configuration": config_name,

                        "predictive_weight": weight,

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

                progress.update(1)

            if (query_index + 1) % 20 == 0:

                pd.DataFrame(
                    predictive_verification_records
                ).to_csv(
                    DEVELOPMENT_DIR /
                    "predictive_relevance_verification.csv",
                    index=False
                )


predictive_verification_df = pd.DataFrame(
    predictive_verification_records
)

predictive_verification_df.to_csv(
    DEVELOPMENT_DIR /
    "predictive_relevance_verification.csv",
    index=False
)

assert len(predictive_verification_df) == 1836

assert not predictive_verification_df.duplicated([
    "configuration",
    "fold",
    "query_id",
    "method",
    "seed"
]).any()

print("Completed records:",
      len(predictive_verification_df))

print(
    "Runtime:",
    round(time.perf_counter() - start_time, 2),
    "seconds"
)

print("\nPASS: Predictive relevance verification completed.")


# Original notebook index 277; execution_count=93
verification_metric_records = []

for group_key, group in (
    predictive_verification_df.groupby([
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

    verification_metric_records.append({

        "configuration": configuration,

        "method": method,

        "seed": seed,

        "companies": len(group),

        **metrics
    })

predictive_verification_metrics = pd.DataFrame(
    verification_metric_records
)

predictive_verification_summary = (
    predictive_verification_metrics.groupby([
        "configuration",
        "method"
    ])
    .agg(

        companies=("companies", "first"),

        mean_macro_f1=("macro_f1", "mean"),

        macro_f1_seed_std=("macro_f1", "std"),

        mean_accuracy=("accuracy", "mean"),

        mean_balanced_accuracy=(
            "balanced_accuracy", "mean"
        ),

        mean_roc_auc=("roc_auc", "mean"),

        failure_recall=("failure_recall", "mean"),

        success_recall=("success_recall", "mean"),

        mean_mcc=("mcc", "mean")
    )
    .reset_index()
    .sort_values(
        "mean_macro_f1",
        ascending=False
    )
)

display(
    predictive_verification_summary.round(4)
)

predictive_verification_summary.to_csv(
    DEVELOPMENT_DIR /
    "predictive_verification_summary.csv",
    index=False
)

predictive_verification_metrics.to_csv(
    DEVELOPMENT_DIR /
    "predictive_verification_seed_metrics.csv",
    index=False
)

print("\nPASS: Verification metrics calculated.")


# Original notebook index 278; execution_count=94
verification_baseline_records = []

for key in verification_keys:

    fold_name, query_id = key

    graph = primary_graphs[key]

    fold = development_processed[fold_name]

    prior = development_priors[fold_name]

    actual = int(label_lookup.loc[query_id])

    selected = np.arange(CONTEXT_K)

    for adjusted in [False, True]:

        prediction, score = (
            development_context_prediction(
                graph,
                selected,
                prior,
                prior_adjusted=adjusted
            )
        )

        verification_baseline_records.append({

            "method": (
                "Top10_AdjustedVoting"
                if adjusted
                else "Top10_StandardVoting"
            ),

            "query_id": query_id,

            "fold": fold_name,

            "actual_label": actual,

            "prediction": prediction,

            "success_score": score
        })

    validation_index = np.flatnonzero(
        fold["validation_metadata"]["company_id"]
        .to_numpy() == query_id
    )[0]

    X = fold["X_validation"][
        validation_index:validation_index + 1
    ]

    model = predictive_models[fold_name]

    verification_baseline_records.append({

        "method": "WeightedLogisticRegression",

        "query_id": query_id,

        "fold": fold_name,

        "actual_label": actual,

        "prediction": int(model.predict(X)[0]),

        "success_score": float(
            model.predict_proba(X)[0, 1]
        )
    })


verification_baseline_df = pd.DataFrame(
    verification_baseline_records
)

assert len(verification_baseline_df) == 153 * 3

baseline_summary_records = []

for method, group in (
    verification_baseline_df.groupby("method")
):

    assert len(group) == 153
    assert group["query_id"].is_unique

    metrics = evaluate_predictions(
        group["actual_label"],
        group["prediction"],
        group["success_score"]
    )

    baseline_summary_records.append({

        "method": method,

        "companies": len(group),

        **metrics
    })

verification_baseline_summary = pd.DataFrame(
    baseline_summary_records
)

display(
    verification_baseline_summary[[
        "method",
        "companies",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "failure_recall",
        "success_recall",
        "roc_auc",
        "mcc"
    ]].round(4)
)

verification_baseline_df.to_csv(
    DEVELOPMENT_DIR /
    "predictive_verification_baselines.csv",
    index=False
)

verification_baseline_summary.to_csv(
    DEVELOPMENT_DIR /
    "predictive_verification_baseline_summary.csv",
    index=False
)

print("\nPASS: Matched baselines evaluated.")
