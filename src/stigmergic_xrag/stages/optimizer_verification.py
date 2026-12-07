"""One-swap local search and held-out development query verification.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 249; execution_count=62
FINAL_TUNED_ACO_CONFIG = (
    OPTIMIZED_ACO_CONFIG.copy()
)

with open(
    DEVELOPMENT_DIR / "tuned_aco_config.json",
    "w"
) as file:

    json.dump(
        FINAL_TUNED_ACO_CONFIG,
        file,
        indent=4
    )

print(
    json.dumps(
        FINAL_TUNED_ACO_CONFIG,
        indent=4
    )
)

print("\nPASS: Hyperparameter tuning completed.")


# Original notebook index 250; execution_count=63
# Definition centralized in development_algorithms.py.


# Verify against the original fitness function.

validation_selections = np.array([

    np.random.default_rng(seed).choice(
        50,
        size=10,
        replace=False
    )

    for seed in range(100)
])

batch_scores = development_batch_fitness(
    sample_graph,
    validation_selections
)

individual_scores = np.array([

    development_context_fitness(
        sample_graph,
        selection
    )

    for selection in validation_selections
])

assert np.allclose(
    batch_scores,
    individual_scores,
    atol=1e-10
)

print("Validated selections:", len(batch_scores))

print(
    "Maximum numerical difference:",
    np.max(
        np.abs(
            batch_scores - individual_scores
        )
    )
)

print("\nPASS: Vectorized fitness verified.")


# Original notebook index 251; execution_count=64
LOCAL_SEARCH_MAX_ROUNDS = 10


# Definition centralized in development_algorithms.py.


print("One-swap local search initialized.")


# Original notebook index 252; execution_count=65
greedy_sample = development_greedy(
    sample_graph
)

aco_sample = run_development_aco(
    sample_graph,
    FINAL_TUNED_ACO_CONFIG,
    seed=SEED
)

greedy_refined = development_local_search(
    sample_graph,
    greedy_sample["selected"]
)

aco_refined = development_local_search(
    sample_graph,
    aco_sample["selected"]
)

smoke_comparison = pd.DataFrame([

    {
        "method": "Greedy",
        "fitness": greedy_sample["fitness"]
    },

    {
        "method": "Greedy_LocalSearch",
        "fitness": greedy_refined["fitness"],
        "accepted_swaps":
            greedy_refined["accepted_swaps"]
    },

    {
        "method": "Optimized_ACO",
        "fitness": aco_sample["fitness"]
    },

    {
        "method": "ACO_LocalSearch",
        "fitness": aco_refined["fitness"],
        "accepted_swaps":
            aco_refined["accepted_swaps"]
    }
])

display(smoke_comparison.round(8))

print("\nPASS: Local search smoke test completed.")


# Original notebook index 253; execution_count=71
verification_keys = sorted(

    set(primary_graphs.keys())

    - set(screening_keys)
)

VERIFICATION_SEEDS = [789, 2026, 31415]

assert len(verification_keys) == 153

assert set(verification_keys).isdisjoint(
    set(screening_keys)
)

verification_manifest = pd.DataFrame(
    verification_keys,
    columns=["fold", "query_id"]
)

verification_manifest.to_csv(
    DEVELOPMENT_DIR /
    "aco_verification_manifest.csv",
    index=False
)

print("Screening queries:", len(screening_keys))

print(
    "Unused verification queries:",
    len(verification_keys)
)

print("Verification seeds:", VERIFICATION_SEEDS)

display(
    verification_manifest["fold"].value_counts()
)

print("\nPASS: Verification population established.")


# Original notebook index 254; execution_count=72
VERIFICATION_METHODS = [
    "Original_ACO",
    "Optimized_ACO",
    "ACO_NoPheromone",
    "Greedy",
    "Greedy_LocalSearch",
    "ACO_LocalSearch",
    "RandomSearch1500"
]

NO_PHEROMONE_CONFIG = (
    FINAL_TUNED_ACO_CONFIG.copy()
)

NO_PHEROMONE_CONFIG["alpha"] = 0.0

print(
    "Verification methods:",
    len(VERIFICATION_METHODS)
)

print(
    "Expected experiment records:",
    len(verification_keys)
    * len(VERIFICATION_SEEDS)
    * len(VERIFICATION_METHODS)
)


# Original notebook index 255; execution_count=73
verification_records = []

VERIFICATION_PATH = (
    DEVELOPMENT_DIR /
    "aco_verification_results.csv"
)

verification_start = time.perf_counter()


def save_verification_record(
    key,
    method,
    seed,
    graph,
    result,
    runtime,
    sampled_solutions=0,
    local_evaluations=0,
    partial_evaluations=0
):

    selected = result["selected"]

    components = development_context_components(
        graph,
        selected
    )

    assert len(selected) == CONTEXT_K

    assert len(set(selected)) == CONTEXT_K

    verification_records.append({

        "fold": key[0],
        "query_id": key[1],
        "method": method,
        "seed": seed,

        "fitness": result["fitness"],

        "runtime_seconds": runtime,

        "sampled_solutions": sampled_solutions,

        "local_evaluations": local_evaluations,

        "partial_evaluations":
            partial_evaluations,

        "failure_peers": int(
            (
                graph["labels"][selected] == 0
            ).sum()
        ),

        "selected_candidates": json.dumps(
            graph["candidate_ids"][
                selected
            ].tolist()
        ),

        **components
    })


for query_index, key in enumerate(
    tqdm(verification_keys)
):

    graph = primary_graphs[key]

    # Deterministic methods: execute only once.

    start = time.perf_counter()

    greedy = development_greedy(graph)

    greedy_runtime = time.perf_counter() - start

    greedy_partial_evaluations = sum(
        range(
            len(graph["candidate_ids"]) - CONTEXT_K + 1,
            len(graph["candidate_ids"]) + 1
        )
    )

    start = time.perf_counter()

    greedy_local = development_local_search(
        graph,
        greedy["selected"]
    )

    greedy_local_runtime = (
        time.perf_counter() - start
    )

    for seed in VERIFICATION_SEEDS:

        run_seed = seed + query_index

        # Reuse deterministic results for paired comparison.

        save_verification_record(
            key, "Greedy", seed, graph,
            greedy, greedy_runtime,
            partial_evaluations=greedy_partial_evaluations
        )

        save_verification_record(
            key, "Greedy_LocalSearch", seed, graph,
            greedy_local,
            greedy_runtime + greedy_local_runtime,
            local_evaluations=(
                greedy_local["local_evaluations"]
            ),
            partial_evaluations=greedy_partial_evaluations
        )

        # Original ACO.

        original = run_development_aco(
            graph,
            ACO_CONFIG,
            seed=run_seed
        )

        save_verification_record(
            key, "Original_ACO", seed, graph,
            original,
            original["runtime_seconds"],
            sampled_solutions=(
                original["solutions_evaluated"]
            )
        )

        # Optimized ACO.

        optimized = run_development_aco(
            graph,
            FINAL_TUNED_ACO_CONFIG,
            seed=run_seed
        )

        save_verification_record(
            key, "Optimized_ACO", seed, graph,
            optimized,
            optimized["runtime_seconds"],
            sampled_solutions=(
                optimized["solutions_evaluated"]
            )
        )

        # Optimized ACO with local refinement.

        start = time.perf_counter()

        optimized_local = development_local_search(
            graph,
            optimized["selected"]
        )

        local_runtime = (
            time.perf_counter() - start
        )

        save_verification_record(
            key, "ACO_LocalSearch", seed, graph,
            optimized_local,
            optimized["runtime_seconds"]
            + local_runtime,
            sampled_solutions=(
                optimized["solutions_evaluated"]
            ),
            local_evaluations=(
                optimized_local["local_evaluations"]
            )
        )

        # Remove pheromone influence.

        no_pheromone = run_development_aco(
            graph,
            NO_PHEROMONE_CONFIG,
            seed=run_seed
        )

        save_verification_record(
            key, "ACO_NoPheromone", seed, graph,
            no_pheromone,
            no_pheromone["runtime_seconds"],
            sampled_solutions=(
                no_pheromone["solutions_evaluated"]
            )
        )

        # Matched-budget Random Search.

        start = time.perf_counter()

        random_result = development_random_search(
            graph,
            budget=1500,
            seed=run_seed
        )

        random_runtime = (
            time.perf_counter() - start
        )

        save_verification_record(
            key, "RandomSearch1500", seed, graph,
            random_result,
            random_runtime,
            sampled_solutions=1500
        )

    # Save intermediate results every 10 queries.

    if (query_index + 1) % 10 == 0:

        pd.DataFrame(
            verification_records
        ).to_csv(
            VERIFICATION_PATH,
            index=False
        )


verification_results = pd.DataFrame(
    verification_records
)

verification_results.to_csv(
    VERIFICATION_PATH,
    index=False
)

assert len(verification_results) == 153 * 3 * 7

assert not verification_results.duplicated(
    ["fold", "query_id", "method", "seed"]
).any()

print(
    "Completed records:",
    len(verification_results)
)

print(
    "Total runtime:",
    round(
        time.perf_counter() - verification_start,
        2
    ),
    "seconds"
)

print("\nPASS: Optimization verification completed.")


# Original notebook index 256; execution_count=74
verification_stability = (

    verification_results.groupby(
        ["method", "fold", "query_id"]
    )["fitness"]

    .std()

    .groupby("method")

    .mean()

    .rename("mean_seed_std")
)

verification_summary = (

    verification_results.groupby("method")

    .agg(
        records=("fitness", "size"),

        companies=("query_id", "nunique"),

        mean_fitness=("fitness", "mean"),

        mean_runtime=(
            "runtime_seconds", "mean"
        ),

        mean_sampled_solutions=(
            "sampled_solutions", "mean"
        ),

        mean_local_evaluations=(
            "local_evaluations", "mean"
        ),

        mean_partial_evaluations=(
            "partial_evaluations", "mean"
        ),

        mean_failure_peers=(
            "failure_peers", "mean"
        )
    )

    .join(verification_stability)

    .reset_index()

    .sort_values(
        "mean_fitness",
        ascending=False
    )
)

display(
    verification_summary.round(6)
)

verification_summary.to_csv(
    DEVELOPMENT_DIR /
    "aco_verification_summary.csv",
    index=False
)


# Original notebook index 257; execution_count=75
company_level_fitness = (

    verification_results.groupby(
        ["fold", "query_id", "method"]
    )["fitness"]

    .mean()

    .unstack("method")
)

assert len(company_level_fitness) == 153

assert not company_level_fitness.isna().any().any()

comparison_pairs = [

    ("Optimized_ACO", "Original_ACO"),

    ("Optimized_ACO", "Greedy"),

    ("Optimized_ACO", "ACO_NoPheromone"),

    ("Optimized_ACO", "RandomSearch1500"),

    ("ACO_LocalSearch", "Greedy"),

    ("ACO_LocalSearch", "Greedy_LocalSearch"),

    ("ACO_LocalSearch", "Optimized_ACO")
]

comparison_records = []

for proposed, baseline in comparison_pairs:

    differences = (

        company_level_fitness[proposed]

        - company_level_fitness[baseline]
    )

    comparison_records.append({

        "method": proposed,

        "comparator": baseline,

        "companies": len(differences),

        "mean_difference": differences.mean(),

        "median_difference": differences.median(),

        "wins": int(
            (differences > 1e-10).sum()
        ),

        "losses": int(
            (differences < -1e-10).sum()
        ),

        "ties": int(
            (differences.abs() <= 1e-10).sum()
        )
    })

verification_comparisons = pd.DataFrame(
    comparison_records
)

display(
    verification_comparisons.round(6)
)

verification_comparisons.to_csv(
    DEVELOPMENT_DIR /
    "aco_verification_comparisons.csv",
    index=False
)


# Original notebook index 258; execution_count=76
plot_data = verification_summary.sort_values(
    "mean_fitness"
)

plt.figure(figsize=(11, 6))

plt.barh(
    plot_data["method"],
    plot_data["mean_fitness"]
)

for i, value in enumerate(
    plot_data["mean_fitness"]
):

    plt.text(
        value + 0.001,
        i,
        f"{value:.6f}",
        va="center"
    )

plt.xlabel("Mean context fitness")

plt.title(
    "ACO Verification — 153 Unused Development Queries"
)

plt.xlim(0, 1)

plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

plt.savefig(
    DEVELOPMENT_DIR /
    "aco_verification_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
