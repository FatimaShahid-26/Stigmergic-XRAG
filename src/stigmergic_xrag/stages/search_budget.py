"""Search budget screening, fixed population and convergence plots.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 221; execution_count=36
# Definition centralized in development_algorithms.py.


# Definition centralized in development_algorithms.py.


# Definition centralized in development_algorithms.py.


sample_graph = next(
    iter(primary_graphs.values())
)

sample_selection = np.arange(10)

sample_components = development_context_components(
    sample_graph,
    sample_selection
)

sample_fitness = development_context_fitness(
    sample_graph,
    sample_selection
)

assert 0 <= sample_fitness <= 1

print("Sample fitness components:")

print(json.dumps(
    sample_components,
    indent=4
))

print("\nSample fitness:", sample_fitness)

print("\nPASS: Fitness function initialized.")


# Original notebook index 223; execution_count=38
sample_result = run_development_aco(

    graph=sample_graph,

    config=ACO_CONFIG,

    seed=SEED
)

sample_selected = sample_result["selected"]

print("Selected candidates:",
      len(sample_selected))

print("Unique candidates:",
      len(set(sample_selected)))

print(
    "Fitness:",
    round(sample_result["fitness"], 6)
)

print(
    "Runtime:",
    round(sample_result["runtime_seconds"], 4)
)

print(
    "Evaluated solutions:",
    sample_result["solutions_evaluated"]
)

print(
    "Selected failures:",
    int(
        (
            sample_graph["labels"][sample_selected]
            == 0
        ).sum()
    )
)

print("\nFitness components:")

print(
    json.dumps(
        development_context_components(
            sample_graph,
            sample_selected
        ),
        indent=4
    )
)

plt.figure(figsize=(9, 4))

plt.plot(
    range(
        1,
        len(sample_result["convergence"]) + 1
    ),
    sample_result["convergence"],
    marker="o",
    markersize=3
)

plt.xlabel("Iteration")
plt.ylabel("Best fitness so far")
plt.title("Development ACO Convergence — Smoke Test")
plt.grid(alpha=0.3)
plt.show()

print("\nPASS: ACO smoke test completed.")


# Original notebook index 224; execution_count=39
SEARCH_CONFIGURATIONS = [

    ("A0_Original", 15, 20),

    ("A1", 10, 30),

    ("A2", 30, 10),

    ("A3", 30, 50),

    ("A4", 50, 30),

    ("A5", 50, 100),

    ("A6", 100, 50)
]

search_configs = {}

for name, ants, iterations in SEARCH_CONFIGURATIONS:

    config = ACO_CONFIG.copy()

    config.update({

        "n_ants": ants,

        "n_iterations": iterations,

        "elite_ants": max(
            1,
            round(ants * 0.20)
        )
    })

    search_configs[name] = config


search_configuration_df = pd.DataFrame([

    {
        "configuration": name,

        "ants": config["n_ants"],

        "iterations": config["n_iterations"],

        "elite_ants": config["elite_ants"],

        "solutions_per_query":
            config["n_ants"]
            * config["n_iterations"],

        "budget_multiplier": (
            config["n_ants"]
            * config["n_iterations"]
            / 300
        )
    }

    for name, config in search_configs.items()
])

display(search_configuration_df)

search_configuration_df.to_csv(
    DEVELOPMENT_DIR / "aco_search_configurations.csv",
    index=False
)


# Original notebook index 225; execution_count=40
screening_rng = np.random.default_rng(SEED)

screening_keys = []

for fold_name in [
    "Fold_2008",
    "Fold_2009"
]:

    fold_keys = sorted([

        key

        for key in primary_graphs

        if key[0] == fold_name
    ])

    selected_indices = screening_rng.choice(

        len(fold_keys),

        size=20,

        replace=False
    )

    screening_keys.extend([

        fold_keys[index]

        for index in selected_indices
    ])


SCREENING_SEEDS = [42, 123, 456]

assert len(screening_keys) == 40

assert len(set(screening_keys)) == 40

screening_manifest = pd.DataFrame(

    screening_keys,

    columns=["fold", "query_id"]
)

screening_manifest.to_csv(
    DEVELOPMENT_DIR / "aco_screening_manifest.csv",
    index=False
)

print("Screening queries:",
      len(screening_keys))

print("Random seeds:",
      SCREENING_SEEDS)

print("Configurations:",
      len(search_configs))

print(
    "Total optimization runs:",
    len(screening_keys)
    * len(SCREENING_SEEDS)
    * len(search_configs)
)

print("\nPASS: Fixed screening population established.")


# Original notebook index 226; execution_count=41
search_experiment_records = []

SEARCH_RESULTS_PATH = (
    DEVELOPMENT_DIR
    / "aco_search_budget_results.csv"
)

search_start = time.perf_counter()

total_runs = (

    len(search_configs)

    * len(screening_keys)

    * len(SCREENING_SEEDS)
)

with tqdm(total=total_runs) as progress:

    for config_name, config in search_configs.items():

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

                search_experiment_records.append({

                    "configuration": config_name,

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

                    "first_iteration_fitness":
                        result["convergence"][0],

                    "convergence_gain": (

                        result["fitness"]

                        - result["convergence"][0]
                    ),

                    **components
                })

                progress.update(1)

                progress.set_postfix({
                    "config": config_name
                })

        # Save after every configuration.

        pd.DataFrame(
            search_experiment_records
        ).to_csv(
            SEARCH_RESULTS_PATH,
            index=False
        )


search_results_df = pd.DataFrame(
    search_experiment_records
)

assert len(search_results_df) == 840

assert not search_results_df.duplicated(

    [
        "configuration",
        "fold",
        "query_id",
        "seed"
    ]

).any()

print("\nCompleted optimization runs:",
      len(search_results_df))

print(
    "Total runtime:",
    round(
        time.perf_counter() - search_start,
        2
    ),
    "seconds"
)

print("\nPASS: Search budget experiments completed.")


# Original notebook index 227; execution_count=42
search_summary = (

    search_results_df.groupby(
        "configuration"
    )

    .agg(

        runs=("fitness", "size"),

        mean_fitness=("fitness", "mean"),

        std_fitness=("fitness", "std"),

        min_fitness=("fitness", "min"),

        max_fitness=("fitness", "max"),

        mean_runtime=("runtime_seconds", "mean"),

        mean_convergence_gain=(
            "convergence_gain", "mean"
        ),

        mean_failure_peers=(
            "failure_peers", "mean"
        )
    )

    .reset_index()
)

original_fitness = search_summary.loc[

    search_summary["configuration"].eq(
        "A0_Original"
    ),

    "mean_fitness"

].iloc[0]


search_summary["fitness_gain"] = (

    search_summary["mean_fitness"]
    - original_fitness
)

search_summary = search_summary.merge(

    search_configuration_df,

    on="configuration",

    validate="one_to_one"
)

search_summary = search_summary.sort_values(
    "mean_fitness",
    ascending=False
)

display(search_summary.round(6))

search_summary.to_csv(

    DEVELOPMENT_DIR
    / "aco_search_budget_summary.csv",

    index=False
)


# Original notebook index 228; execution_count=43
plt.figure(figsize=(10, 6))

plt.scatter(

    search_summary["mean_runtime"],

    search_summary["mean_fitness"],

    s=80
)

for row in search_summary.itertuples():

    plt.annotate(

        row.configuration,

        (
            row.mean_runtime,
            row.mean_fitness
        ),

        xytext=(5, 5),

        textcoords="offset points"
    )

plt.axhline(

    original_fitness,

    linestyle="--",

    label="Original ACO fitness"
)

plt.xlabel("Mean optimization runtime (seconds)")

plt.ylabel("Mean context fitness")

plt.title("ACO Search Budget Sensitivity")

plt.grid(alpha=0.3)

plt.legend()

plt.tight_layout()

plt.savefig(

    DEVELOPMENT_DIR
    / "aco_search_budget_sensitivity.png",

    dpi=300,

    bbox_inches="tight"
)

plt.show()
