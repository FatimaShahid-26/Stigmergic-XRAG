"""Boundary and evaporation/elite sensitivity; selected tuned configuration.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 238; execution_count=51
#cell 218

TUNING_ACO_CONFIG = alpha_beta_configs["AB9"].copy()

print("Updated provisional configuration:")

print(
    json.dumps(
        TUNING_ACO_CONFIG,
        indent=4
    )
)


# Original notebook index 239; execution_count=52
BOUNDARY_PARAMETERS = [

    ("Boundary_Base", 2.0, 5.0),

    ("Boundary_A3", 3.0, 5.0),

    ("Boundary_B8", 2.0, 8.0),

    ("Boundary_A3_B8", 3.0, 8.0),

    ("Boundary_A4_B10", 4.0, 10.0)
]

boundary_configs = {}

for name, alpha, beta in BOUNDARY_PARAMETERS:

    config = TUNING_ACO_CONFIG.copy()

    config.update({
        "alpha": alpha,
        "beta": beta
    })

    boundary_configs[name] = config


display(
    pd.DataFrame([

        {
            "configuration": name,
            "alpha": config["alpha"],
            "beta": config["beta"]
        }

        for name, config in
        boundary_configs.items()
    ])
)

print("Boundary configurations:",
      len(boundary_configs))

print("New optimization runs:", 480)


# Original notebook index 240; execution_count=53
def run_aco_sensitivity(
    configurations,
    output_filename,
    reused_records=None
):

    if reused_records is None:
        reused_records = {}

    records = []

    output_path = (
        DEVELOPMENT_DIR / output_filename
    )

    experiment_start = time.perf_counter()

    for config_name, config in tqdm(
        configurations.items()
    ):

        if config_name in reused_records:

            reused = (
                reused_records[config_name]
                .copy()
            )

            reused["configuration"] = config_name

            for parameter in [
                "alpha",
                "beta",
                "evaporation",
                "elite_ants"
            ]:

                reused[parameter] = (
                    config[parameter]
                )

            records.extend(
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

                    records.append({

                        "configuration": config_name,

                        "fold": key[0],

                        "query_id": key[1],

                        "seed": seed,

                        "alpha": config["alpha"],

                        "beta": config["beta"],

                        "evaporation":
                            config["evaporation"],

                        "elite_ants":
                            config["elite_ants"],

                        "fitness":
                            result["fitness"],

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

        pd.DataFrame(records).to_csv(
            output_path,
            index=False
        )

    results = pd.DataFrame(records)

    expected = (
        len(configurations)
        * len(screening_keys)
        * len(SCREENING_SEEDS)
    )

    assert len(results) == expected

    assert not results.duplicated([
        "configuration",
        "fold",
        "query_id",
        "seed"
    ]).any()

    print("Completed records:", len(results))

    print(
        "Total runtime:",
        round(
            time.perf_counter()
            - experiment_start,
            2
        ),
        "seconds"
    )

    return results


print("Reusable ACO sensitivity runner initialized.")


# Original notebook index 241; execution_count=54
boundary_results = run_aco_sensitivity(

    configurations=boundary_configs,

    output_filename=(
        "aco_boundary_results.csv"
    ),

    reused_records={

        "Boundary_Base": alpha_beta_results[
            alpha_beta_results["configuration"]
            .eq("AB9")
        ]
    }
)

print("\nPASS: Boundary experiments completed.")


# Original notebook index 242; execution_count=55
def summarize_aco_sensitivity(results):

    stability = (

        results.groupby([
            "configuration",
            "fold",
            "query_id"
        ])["fitness"]

        .std()

        .groupby("configuration")

        .mean()

        .rename("mean_seed_std")
    )

    summary = (

        results.groupby([
            "configuration",
            "alpha",
            "beta",
            "evaporation",
            "elite_ants"
        ])

        .agg(
            runs=("fitness", "size"),

            mean_fitness=(
                "fitness", "mean"
            ),

            mean_runtime=(
                "runtime_seconds", "mean"
            ),

            mean_failure_peers=(
                "failure_peers", "mean"
            )
        )

        .reset_index()
    )

    summary = summary.merge(
        stability,
        on="configuration"
    )

    return summary.sort_values(
        "mean_fitness",
        ascending=False
    )


boundary_summary = summarize_aco_sensitivity(
    boundary_results
)

display(boundary_summary.round(6))

boundary_summary.to_csv(

    DEVELOPMENT_DIR /
    "aco_boundary_summary.csv",

    index=False
)


# Original notebook index 243; execution_count=56
best_boundary_name = boundary_summary.iloc[0][
    "configuration"
]

BEST_AB_CONFIG = boundary_configs[
    best_boundary_name
].copy()

print("Best boundary configuration:",
      best_boundary_name)

print(
    json.dumps(
        BEST_AB_CONFIG,
        indent=4
    )
)

greedy_fitness = (
    development_benchmark_df.loc[

        development_benchmark_df["method"]
        .eq("Greedy"),

        "fitness"
    ].mean()
)

best_boundary_fitness = (
    boundary_summary.iloc[0]["mean_fitness"]
)

print(
    "\nBest ACO fitness:",
    round(best_boundary_fitness, 6)
)

print(
    "Greedy fitness:",
    round(greedy_fitness, 6)
)

print(
    "ACO minus Greedy:",
    round(
        best_boundary_fitness
        - greedy_fitness,
        6
    )
)


# Original notebook index 244; execution_count=57
EVAPORATION_PARAMETERS = [

    ("EV1", 0.10, 6),

    ("EV2", 0.20, 6),

    ("EV3", 0.30, 6),

    ("EV4", 0.50, 6),

    ("EV5", 0.20, 3),

    ("EV6", 0.20, 9)
]

evaporation_configs = {}

for name, evaporation, elite in (
    EVAPORATION_PARAMETERS
):

    config = BEST_AB_CONFIG.copy()

    config.update({

        "evaporation": evaporation,

        "elite_ants": elite
    })

    evaporation_configs[name] = config


display(
    pd.DataFrame([

        {
            "configuration": name,

            "alpha": config["alpha"],

            "beta": config["beta"],

            "evaporation":
                config["evaporation"],

            "elite_ants":
                config["elite_ants"]
        }

        for name, config in
        evaporation_configs.items()
    ])
)


# Original notebook index 245; execution_count=58
evaporation_results = run_aco_sensitivity(

    configurations=evaporation_configs,

    output_filename=(
        "aco_evaporation_results.csv"
    ),

    reused_records={

        "EV2": boundary_results[

            boundary_results["configuration"]
            .eq(best_boundary_name)
        ]
    }
)

print("\nPASS: Evaporation experiments completed.")


# Original notebook index 246; execution_count=59
evaporation_summary = (
    summarize_aco_sensitivity(
        evaporation_results
    )
)

display(
    evaporation_summary.round(6)
)

evaporation_summary.to_csv(

    DEVELOPMENT_DIR /
    "aco_evaporation_summary.csv",

    index=False
)


# Original notebook index 247; execution_count=60
best_evaporation_name = (
    evaporation_summary.iloc[0][
        "configuration"
    ]
)

OPTIMIZED_ACO_CONFIG = evaporation_configs[
    best_evaporation_name
].copy()

optimized_records = evaporation_results[

    evaporation_results["configuration"]
    .eq(best_evaporation_name)
].copy()

greedy_records = development_benchmark_df[

    development_benchmark_df["method"]
    .eq("Greedy")
][[
    "fold",
    "query_id",
    "seed",
    "fitness",
    "runtime_seconds"
]].copy()

paired_optimizer_comparison = (
    optimized_records.merge(

        greedy_records,

        on=[
            "fold",
            "query_id",
            "seed"
        ],

        suffixes=("_aco", "_greedy"),

        validate="one_to_one"
    )
)

paired_optimizer_comparison["difference"] = (

    paired_optimizer_comparison["fitness_aco"]

    - paired_optimizer_comparison["fitness_greedy"]
)

differences = (
    paired_optimizer_comparison["difference"]
)

tolerance = 1e-10

print("Optimized ACO configuration:")

print(
    json.dumps(
        OPTIMIZED_ACO_CONFIG,
        indent=4
    )
)

print(
    "\nACO mean fitness:",
    round(
        paired_optimizer_comparison[
            "fitness_aco"
        ].mean(),
        6
    )
)

print(
    "Greedy mean fitness:",
    round(
        paired_optimizer_comparison[
            "fitness_greedy"
        ].mean(),
        6
    )
)

print(
    "Mean fitness difference:",
    round(differences.mean(), 6)
)

print(
    "\nACO wins:",
    int((differences > tolerance).sum())
)

print(
    "Greedy wins:",
    int((differences < -tolerance).sum())
)

print(
    "Ties:",
    int(
        (
            differences.abs() <= tolerance
        ).sum()
    )
)

paired_optimizer_comparison.to_csv(

    DEVELOPMENT_DIR /
    "optimized_aco_vs_greedy.csv",

    index=False
)

with open(

    DEVELOPMENT_DIR /
    "provisional_optimized_aco_config.json",

    "w"

) as file:

    json.dump(
        OPTIMIZED_ACO_CONFIG,
        file,
        indent=4
    )


# Original notebook index 248; execution_count=61
optimization_progress = pd.DataFrame([

    {
        "stage": "Original ACO",
        "fitness": float(search_summary.loc[search_summary["configuration"].eq("A0_Original"), "mean_fitness"].iloc[0])
    },

    {
        "stage": "Ants + Iterations",
        "fitness": float(search_summary.loc[search_summary["configuration"].eq("A3"), "mean_fitness"].iloc[0])
    },

    {
        "stage": "Alpha + Beta",
        "fitness": float(alpha_beta_summary.loc[alpha_beta_summary["configuration"].eq("AB9"), "mean_fitness"].iloc[0])
    },

    {
        "stage": "Boundary Search",
        "fitness": best_boundary_fitness
    },

    {
        "stage": "Evaporation + Elites",
        "fitness": (
            optimized_records["fitness"].mean()
        )
    }
])

plt.figure(figsize=(11, 5))

plt.plot(

    optimization_progress["stage"],

    optimization_progress["fitness"],

    marker="o",

    linewidth=2,

    label="ACO optimization"
)

plt.axhline(

    greedy_fitness,

    linestyle="--",

    label="Greedy benchmark"
)

for i, row in optimization_progress.iterrows():

    plt.annotate(

        f'{row["fitness"]:.6f}',

        (i, row["fitness"]),

        xytext=(0, 9),

        textcoords="offset points",

        ha="center"
    )

plt.ylabel("Mean fitness")

plt.title(
    "Progressive ACO Hyperparameter Optimization"
)

plt.xticks(rotation=15)

plt.grid(alpha=0.3)

plt.legend()

plt.tight_layout()

plt.savefig(

    DEVELOPMENT_DIR /
    "aco_optimization_progress.png",

    dpi=300,

    bbox_inches="tight"
)

plt.show()
