"""Matched-budget baseline comparison and alpha-beta sensitivity.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 230; execution_count=44
#cell 211

TUNING_ACO_CONFIG = search_configs["A3"].copy()

print("Provisional ACO configuration:")

print(
    json.dumps(
        TUNING_ACO_CONFIG,
        indent=4
    )
)


# Original notebook index 232; execution_count=46
development_benchmark_records = []

for query_index, key in enumerate(
    tqdm(screening_keys)
):

    graph = primary_graphs[key]

    start = time.perf_counter()

    greedy = development_greedy(graph)

    greedy_runtime = (
        time.perf_counter() - start
    )

    for seed in SCREENING_SEEDS:

        development_benchmark_records.append({
            "method": "Greedy",
            "fold": key[0],
            "query_id": key[1],
            "seed": seed,
            "fitness": greedy["fitness"],
            "runtime_seconds": greedy_runtime
        })

        start = time.perf_counter()

        random_result = development_random_search(
            graph,
            budget=1500,
            seed=seed + query_index
        )

        random_runtime = (
            time.perf_counter() - start
        )

        development_benchmark_records.append({
            "method": "RandomSearch1500",
            "fold": key[0],
            "query_id": key[1],
            "seed": seed,
            "fitness": random_result["fitness"],
            "runtime_seconds": random_runtime
        })


development_benchmark_df = pd.DataFrame(
    development_benchmark_records
)

aco_a3_records = search_results_df.loc[
    search_results_df["configuration"].eq("A3"),
    [
        "fold",
        "query_id",
        "seed",
        "fitness",
        "runtime_seconds"
    ]
].copy()

aco_a3_records["method"] = "ACO_A3"

development_benchmark_df = pd.concat(
    [
        development_benchmark_df,
        aco_a3_records
    ],
    ignore_index=True
)

display(
    development_benchmark_df.groupby("method").agg(
        records=("fitness", "size"),
        mean_fitness=("fitness", "mean"),
        mean_runtime=("runtime_seconds", "mean")
    ).round(6)
)

development_benchmark_df.to_csv(
    DEVELOPMENT_DIR /
    "development_optimization_benchmarks.csv",
    index=False
)


# Original notebook index 233; execution_count=47
from itertools import product

ALPHA_VALUES = [0.5, 1.0, 2.0]

BETA_VALUES = [1.0, 2.0, 5.0]

alpha_beta_configs = {}

for index, (alpha, beta) in enumerate(
    product(ALPHA_VALUES, BETA_VALUES),
    start=1
):

    config = TUNING_ACO_CONFIG.copy()

    config.update({
        "alpha": alpha,
        "beta": beta
    })

    alpha_beta_configs[f"AB{index}"] = config


alpha_beta_config_df = pd.DataFrame([

    {
        "configuration": name,
        "alpha": config["alpha"],
        "beta": config["beta"],
        "ants": config["n_ants"],
        "iterations": config["n_iterations"]
    }

    for name, config in
    alpha_beta_configs.items()
])

display(alpha_beta_config_df)

print(
    "Total planned runs:",
    len(alpha_beta_configs)
    * len(screening_keys)
    * len(SCREENING_SEEDS)
)


# Original notebook index 234; execution_count=48
alpha_beta_records = []

ALPHA_BETA_PATH = (
    DEVELOPMENT_DIR /
    "aco_alpha_beta_results.csv"
)

for config_name, config in tqdm(
    alpha_beta_configs.items()
):

    # Reuse A3 because AB5 has identical parameters,
    # query population and random seeds.

    if (
        config["alpha"] == 1.0
        and config["beta"] == 2.0
    ):

        reused = search_results_df[
            search_results_df["configuration"].eq(
                "A3"
            )
        ].copy()

        reused["configuration"] = config_name
        reused["alpha"] = config["alpha"]
        reused["beta"] = config["beta"]

        alpha_beta_records.extend(
            reused.to_dict("records")
        )

    else:

        for query_index, key in enumerate(
            screening_keys
        ):

            graph = primary_graphs[key]

            for seed in SCREENING_SEEDS:

                result = run_development_aco(
                    graph,
                    config,
                    seed=seed + query_index
                )

                components = (
                    development_context_components(
                        graph,
                        result["selected"]
                    )
                )

                alpha_beta_records.append({
                    "configuration": config_name,
                    "alpha": config["alpha"],
                    "beta": config["beta"],
                    "fold": key[0],
                    "query_id": key[1],
                    "seed": seed,
                    "fitness": result["fitness"],
                    "runtime_seconds":
                        result["runtime_seconds"],
                    "solutions_evaluated":
                        result["solutions_evaluated"],
                    "failure_peers": int(
                        (
                            graph["labels"][
                                result["selected"]
                            ] == 0
                        ).sum()
                    ),
                    **components
                })

    pd.DataFrame(
        alpha_beta_records
    ).to_csv(
        ALPHA_BETA_PATH,
        index=False
    )


alpha_beta_results = pd.DataFrame(
    alpha_beta_records
)

assert len(alpha_beta_results) == 1080

assert not alpha_beta_results.duplicated(
    [
        "configuration",
        "fold",
        "query_id",
        "seed"
    ]
).any()

print("Total experiment records:",
      len(alpha_beta_results))

print("New optimization runs: 960")

print("Reused optimization runs: 120")

print("\nPASS: Alpha-beta experiments completed.")


# Original notebook index 235; execution_count=49
seed_stability = (
    alpha_beta_results.groupby(
        ["configuration", "fold", "query_id"]
    )["fitness"]
    .std()
    .groupby("configuration")
    .mean()
    .rename("mean_seed_std")
)

alpha_beta_summary = (
    alpha_beta_results.groupby(
        ["configuration", "alpha", "beta"]
    )
    .agg(
        runs=("fitness", "size"),
        mean_fitness=("fitness", "mean"),
        mean_runtime=("runtime_seconds", "mean"),
        mean_failure_peers=("failure_peers", "mean")
    )
    .reset_index()
)

alpha_beta_summary = alpha_beta_summary.merge(
    seed_stability,
    on="configuration"
)

alpha_beta_summary = alpha_beta_summary.sort_values(
    "mean_fitness",
    ascending=False
)

display(alpha_beta_summary.round(6))

alpha_beta_summary.to_csv(
    DEVELOPMENT_DIR /
    "aco_alpha_beta_summary.csv",
    index=False
)


# Original notebook index 236; execution_count=50
alpha_beta_matrix = alpha_beta_summary.pivot(
    index="alpha",
    columns="beta",
    values="mean_fitness"
)

fig, ax = plt.subplots(figsize=(8, 5))

image = ax.imshow(
    alpha_beta_matrix.values,
    cmap="viridis",
    aspect="auto"
)

ax.set_xticks(
    range(len(alpha_beta_matrix.columns)),
    labels=alpha_beta_matrix.columns
)

ax.set_yticks(
    range(len(alpha_beta_matrix.index)),
    labels=alpha_beta_matrix.index
)

for i in range(len(alpha_beta_matrix.index)):

    for j in range(
        len(alpha_beta_matrix.columns)
    ):

        ax.text(
            j,
            i,
            f"{alpha_beta_matrix.iloc[i,j]:.6f}",
            ha="center",
            va="center",
            color="white"
        )

ax.set_xlabel("Beta")
ax.set_ylabel("Alpha")

ax.set_title(
    "ACO Alpha-Beta Fitness Sensitivity"
)

fig.colorbar(image, label="Mean Fitness")

plt.tight_layout()

plt.savefig(
    DEVELOPMENT_DIR /
    "aco_alpha_beta_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
