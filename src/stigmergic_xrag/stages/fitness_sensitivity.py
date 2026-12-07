"""Original and alternative fitness objective voting diagnostics.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 259; execution_count=77
SEARCH_OPTIMIZATION_COMPLETE = True

ORIGINAL_FITNESS_WEIGHTS = (
    FITNESS_WEIGHTS.copy()
)

FROZEN_SEARCH_CONFIG = (
    FINAL_TUNED_ACO_CONFIG.copy()
)

with open(
    DEVELOPMENT_DIR / "frozen_search_config.json",
    "w"
) as file:

    json.dump(
        FROZEN_SEARCH_CONFIG,
        file,
        indent=4
    )

print("Frozen ACO search configuration:")

print(
    json.dumps(
        FROZEN_SEARCH_CONFIG,
        indent=4
    )
)

print("\nOriginal fitness weights:")

print(
    json.dumps(
        ORIGINAL_FITNESS_WEIGHTS,
        indent=4
    )
)

print("\nPASS: Search optimization frozen.")


# Original notebook index 260; execution_count=78
FITNESS_CONFIGURATIONS = {

    "W0_Original": {
        "relevance": 0.40,
        "diversity": 0.20,
        "quality": 0.15,
        "contrastive": 0.25
    },

    "W1_RelevanceFocused": {
        "relevance": 0.60,
        "diversity": 0.15,
        "quality": 0.15,
        "contrastive": 0.10
    },

    "W2_ReducedContrastive": {
        "relevance": 0.55,
        "diversity": 0.20,
        "quality": 0.15,
        "contrastive": 0.10
    },

    "W3_NoContrastive": {
        "relevance": 0.60,
        "diversity": 0.25,
        "quality": 0.15,
        "contrastive": 0.00
    },

    "W4_QualityFocused": {
        "relevance": 0.45,
        "diversity": 0.15,
        "quality": 0.30,
        "contrastive": 0.10
    },

    "W5_SimilarityOnly": {
        "relevance": 1.00,
        "diversity": 0.00,
        "quality": 0.00,
        "contrastive": 0.00
    }
}

for name, weights in (
    FITNESS_CONFIGURATIONS.items()
):

    assert np.isclose(
        sum(weights.values()), 1.0
    )

    assert all(
        value >= 0
        for value in weights.values()
    )

fitness_config_df = pd.DataFrame(
    FITNESS_CONFIGURATIONS
).T

display(fitness_config_df)

fitness_config_df.to_csv(
    DEVELOPMENT_DIR /
    "fitness_weight_configurations.csv"
)

print("\nPASS: Fitness configurations verified.")


# Original notebook index 261; execution_count=79
def development_context_prediction(
    graph,
    selected,
    historical_success_prior,
    prior_adjusted=False
):

    selected = np.asarray(
        selected,
        dtype=int
    )

    labels = graph["labels"][selected]

    similarities = (
        graph["relevance"][selected]
    )

    success_score = similarities[
        labels == 1
    ].sum()

    failure_score = similarities[
        labels == 0
    ].sum()

    if prior_adjusted:

        success_score /= (
            historical_success_prior
        )

        failure_score /= (
            1 - historical_success_prior
        )

    total = (
        success_score + failure_score
    )

    score = (
        success_score / total
        if total > 0
        else 0.5
    )

    prediction = int(score >= 0.5)

    return prediction, float(score)


development_priors = {}

for fold_name, fold in (
    development_folds.items()
):

    prior = fold["train"]["label"].mean()

    assert 0 < prior < 1

    development_priors[fold_name] = (
        float(prior)
    )

print("Historical success priors:")

print(
    json.dumps(
        development_priors,
        indent=4
    )
)

screening_label_distribution = pd.Series([

    int(label_lookup.loc[key[1]])

    for key in screening_keys

]).value_counts()

print("\nScreening outcome distribution:")

display(screening_label_distribution)

assert len(screening_label_distribution) == 2

print("\nPASS: Predictive diagnostics initialized.")


# Original notebook index 262; execution_count=80
fitness_sensitivity_records = []

fitness_start = time.perf_counter()

total_aco_runs = (
    len(FITNESS_CONFIGURATIONS)
    * len(screening_keys)
    * len(SCREENING_SEEDS)
)

print("Planned ACO runs:", total_aco_runs)


try:

    with tqdm(total=total_aco_runs) as progress:

        for config_name, weights in (
            FITNESS_CONFIGURATIONS.items()
        ):

            FITNESS_WEIGHTS = weights.copy()

            for query_index, key in enumerate(
                screening_keys
            ):

                graph = primary_graphs[key]

                prior = development_priors[
                    key[0]
                ]

                greedy_result = (
                    development_greedy(graph)
                )

                for seed in SCREENING_SEEDS:

                    aco_result = (
                        run_development_aco(
                            graph,
                            FROZEN_SEARCH_CONFIG,
                            seed=seed + query_index
                        )
                    )

                    for method, result in [

                        ("ACO", aco_result),

                        ("Greedy", greedy_result)

                    ]:

                        selected = result["selected"]

                        components = (
                            development_context_components(
                                graph,
                                selected
                            )
                        )

                        for adjusted in [False, True]:

                            prediction, score = (
                                development_context_prediction(
                                    graph,
                                    selected,
                                    prior,
                                    prior_adjusted=adjusted
                                )
                            )

                            fitness_sensitivity_records.append({

                                "configuration":
                                    config_name,

                                "fold": key[0],

                                "query_id": key[1],

                                "seed": seed,

                                "method": method,

                                "classifier": (
                                    "PriorAdjustedVoting"
                                    if adjusted
                                    else "StandardVoting"
                                ),

                                "actual_label":
                                    int(label_lookup.loc[key[1]]),

                                "prediction": prediction,

                                "success_score": score,

                                "objective_fitness":
                                    result["fitness"],

                                "original_objective_fitness":
                                    development_context_fitness(
                                        graph,
                                        selected,
                                        weights=ORIGINAL_FITNESS_WEIGHTS
                                    ),

                                "failure_peers": int(
                                    (
                                        graph["labels"][selected]
                                        == 0
                                    ).sum()
                                ),

                                "selected_candidates":
                                    json.dumps(
                                        graph["candidate_ids"][
                                            selected
                                        ].tolist()
                                    ),

                                **components
                            })

                    progress.update(1)

                    progress.set_postfix({
                        "weights": config_name
                    })

            pd.DataFrame(
                fitness_sensitivity_records
            ).to_csv(
                DEVELOPMENT_DIR /
                "fitness_sensitivity_results.csv",
                index=False
            )

finally:

    # Restore the original objective even if
    # execution is interrupted.

    FITNESS_WEIGHTS = (
        ORIGINAL_FITNESS_WEIGHTS.copy()
    )


fitness_sensitivity_df = pd.DataFrame(
    fitness_sensitivity_records
)

expected_records = (
    len(FITNESS_CONFIGURATIONS)
    * len(screening_keys)
    * len(SCREENING_SEEDS)
    * 2  # Optimization methods
    * 2  # Voting mechanisms
)

assert len(fitness_sensitivity_df) == (
    expected_records
)

assert not fitness_sensitivity_df.duplicated([

    "configuration",
    "fold",
    "query_id",
    "seed",
    "method",
    "classifier"

]).any()

print(
    "\nTotal experiment records:",
    len(fitness_sensitivity_df)
)

print(
    "Runtime:",
    round(
        time.perf_counter() - fitness_start,
        2
    ),
    "seconds"
)

print("\nPASS: Fitness sensitivity completed.")


# Original notebook index 263; execution_count=81
top10_development_records = []

for key in screening_keys:

    graph = primary_graphs[key]

    selected = np.arange(CONTEXT_K)

    prior = development_priors[key[0]]

    for seed in SCREENING_SEEDS:

        for adjusted in [False, True]:

            prediction, score = (
                development_context_prediction(
                    graph,
                    selected,
                    prior,
                    prior_adjusted=adjusted
                )
            )

            top10_development_records.append({

                "configuration": "Top10_Baseline",

                "fold": key[0],

                "query_id": key[1],

                "seed": seed,

                "method": "Top10",

                "classifier": (
                    "PriorAdjustedVoting"
                    if adjusted
                    else "StandardVoting"
                ),

                "actual_label":
                    int(label_lookup.loc[key[1]]),

                "prediction": prediction,

                "success_score": score,

                "original_objective_fitness":
                    development_context_fitness(
                        graph,
                        selected,
                        ORIGINAL_FITNESS_WEIGHTS
                    ),

                "failure_peers": int(
                    (
                        graph["labels"][selected]
                        == 0
                    ).sum()
                )
            })


top10_development_df = pd.DataFrame(
    top10_development_records
)

assert len(top10_development_df) == 240

fitness_comparison_df = pd.concat(

    [
        fitness_sensitivity_df,
        top10_development_df
    ],

    ignore_index=True
)

print("Top-10 benchmark records:",
      len(top10_development_df))

print("Combined experiment records:",
      len(fitness_comparison_df))

print("\nPASS: Conventional baseline added.")


# Original notebook index 264; execution_count=82
fitness_metric_records = []

group_columns = [
    "configuration",
    "method",
    "classifier",
    "seed"
]

for group_key, group in (
    fitness_comparison_df.groupby(
        group_columns
    )
):

    configuration, method, classifier, seed = (
        group_key
    )

    assert len(group) == 40

    assert group["query_id"].is_unique

    metrics = evaluate_predictions(

        group["actual_label"],

        group["prediction"],

        group["success_score"]
    )

    fitness_metric_records.append({

        "configuration": configuration,

        "method": method,

        "classifier": classifier,

        "seed": seed,

        "companies": len(group),

        "mean_failure_peers":
            group["failure_peers"].mean(),

        "mean_original_fitness":
            group[
                "original_objective_fitness"
            ].mean(),

        **metrics
    })


fitness_seed_metrics = pd.DataFrame(
    fitness_metric_records
)

fitness_predictive_summary = (

    fitness_seed_metrics.groupby([

        "configuration",
        "method",
        "classifier"
    ])

    .agg(

        seeds=("seed", "nunique"),

        mean_macro_f1=("macro_f1", "mean"),

        macro_f1_seed_std=("macro_f1", "std"),

        mean_accuracy=("accuracy", "mean"),

        mean_balanced_accuracy=(
            "balanced_accuracy", "mean"
        ),

        mean_roc_auc=("roc_auc", "mean"),

        mean_failure_recall=(
            "failure_recall", "mean"
        ),

        mean_success_recall=(
            "success_recall", "mean"
        ),

        mean_failure_peers=(
            "mean_failure_peers", "mean"
        ),

        mean_original_fitness=(
            "mean_original_fitness", "mean"
        )
    )

    .reset_index()

    .sort_values(
        "mean_macro_f1",
        ascending=False
    )
)

display(
    fitness_predictive_summary.round(4)
)

fitness_seed_metrics.to_csv(
    DEVELOPMENT_DIR /
    "fitness_seed_metrics.csv",
    index=False
)

fitness_predictive_summary.to_csv(
    DEVELOPMENT_DIR /
    "fitness_predictive_summary.csv",
    index=False
)

print("\nPASS: Predictive evaluation completed.")


# Original notebook index 265; execution_count=83
aco_fitness_comparison = (
    fitness_predictive_summary[
        fitness_predictive_summary[
            "method"
        ].eq("ACO")
    ]
)

display(
    aco_fitness_comparison[
        [
            "configuration",
            "classifier",
            "mean_macro_f1",
            "mean_balanced_accuracy",
            "mean_roc_auc",
            "mean_failure_recall",
            "mean_success_recall",
            "mean_failure_peers",
            "macro_f1_seed_std"
        ]
    ].round(4)
)

print("\nMacro-F1 by objective configuration:")

display(

    aco_fitness_comparison.pivot(

        index="configuration",

        columns="classifier",

        values="mean_macro_f1"

    ).round(4)
)


# Original notebook index 266; execution_count=84
fitness_plot = (
    aco_fitness_comparison.pivot(

        index="configuration",

        columns="classifier",

        values="mean_macro_f1"
    )
)

fitness_plot.plot(

    kind="bar",

    figsize=(12, 6)
)

plt.ylabel("Mean Macro-F1")

plt.xlabel("Fitness configuration")

plt.title(
    "Predictive Sensitivity of ACO Fitness Weights"
)

plt.xticks(rotation=25, ha="right")

plt.ylim(0, 1)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(

    DEVELOPMENT_DIR /
    "fitness_predictive_sensitivity.png",

    dpi=300,

    bbox_inches="tight"
)

plt.show()
