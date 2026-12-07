"""Original ACO, Greedy, MMR, random baselines and objective ablations.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 114; execution_count=120
import numpy as np
import pandas as pd
import time
import json

from sklearn.metrics.pairwise import euclidean_distances

OPTIMIZATION_DIR = PROJECT_DIR / "results/optimization"
OPTIMIZATION_DIR.mkdir(parents=True, exist_ok=True)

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
    "context_k": CONTEXT_K,
    "seed": SEED
}

assert np.isclose(sum(FITNESS_WEIGHTS.values()), 1)

print("Fitness weights:")
print(json.dumps(FITNESS_WEIGHTS, indent=4))

print("\nACO configuration:")
print(json.dumps(ACO_CONFIG, indent=4))

with open(CONFIG_DIR / "aco_config.json", "w") as file:
    json.dump({
        "fitness_weights": FITNESS_WEIGHTS,
        "aco_parameters": ACO_CONFIG
    }, file, indent=4)


# Original notebook index 115; execution_count=121
train_index_lookup = {
    company_id: index
    for index, company_id in enumerate(
        retrieval_train_metadata["company_id"]
    )
}

quality_lookup = quality_df.copy()

quality_lookup["quality_score"] = (
    quality_lookup["funding_amount_coverage"]
    + quality_lookup["valid_age_indicator"]
) / 2

quality_lookup = quality_lookup.set_index(
    "company_id"
)

candidate_graphs = {}

for query_id, group in candidates_df.groupby(
    "query_id", sort=True
):

    group = group.sort_values(
        "candidate_rank"
    ).reset_index(drop=True)

    train_indices = [
        train_index_lookup[candidate_id]
        for candidate_id in group["candidate_id"]
    ]

    vectors = retrieval_X_train[train_indices]

    pairwise_distances = euclidean_distances(
        vectors, vectors
    )

    pairwise_diversity = (
        pairwise_distances
        / (1 + pairwise_distances)
    )

    np.fill_diagonal(pairwise_diversity, 0)

    qualities = quality_lookup.loc[
        group["candidate_id"],
        "quality_score"
    ].to_numpy(dtype=float)

    candidate_graphs[query_id] = {
        "candidate_ids":
            group["candidate_id"].to_numpy(),

        "ranks":
            group["candidate_rank"].to_numpy(),

        "labels":
            group["candidate_label"].to_numpy(dtype=int),

        "relevance":
            group["similarity"].to_numpy(dtype=float),

        "quality":
            qualities,

        "diversity":
            pairwise_diversity
    }

print("Candidate graphs:", len(candidate_graphs))

example_id = next(iter(candidate_graphs))
example_graph = candidate_graphs[example_id]

print("Example query:", example_id)
print("Candidate nodes:", len(example_graph["labels"]))
print("Diversity matrix:", example_graph["diversity"].shape)

assert len(candidate_graphs) == 407


# Original notebook index 116; execution_count=122
def binary_entropy(p):

    p = np.asarray(p, dtype=float)

    safe_p = np.clip(p, 1e-12, 1 - 1e-12)

    result = (
        -safe_p * np.log2(safe_p)
        -(1 - safe_p) * np.log2(1 - safe_p)
    )

    return np.where(
        (p == 0) | (p == 1),
        0.0,
        result
    )


def context_components(graph, selected):

    selected = np.asarray(selected, dtype=int)

    if len(selected) == 0:
        raise ValueError("Context cannot be empty.")

    relevance = graph["relevance"][selected].mean()

    quality = graph["quality"][selected].mean()

    labels = graph["labels"][selected]

    contrastive = float(
        binary_entropy(labels.mean())
    )

    if len(selected) > 1:

        diversity_matrix = graph["diversity"][
            np.ix_(selected, selected)
        ]

        diversity = (
            diversity_matrix.sum()
            / (len(selected) * (len(selected) - 1))
        )

    else:
        diversity = 0.0

    return {
        "relevance": float(relevance),
        "diversity": float(diversity),
        "quality": float(quality),
        "contrastive": contrastive
    }


def context_fitness(
    graph,
    selected,
    weights=FITNESS_WEIGHTS
):

    components = context_components(
        graph, selected
    )

    score = sum(
        weights[name] * components[name]
        for name in weights
    )

    return float(score)


example_selection = np.arange(CONTEXT_K)

example_components = context_components(
    example_graph,
    example_selection
)

example_score = context_fitness(
    example_graph,
    example_selection
)

print("Example Top-10 components:")
print(example_components)

print("\nCombined fitness:", example_score)

assert 0 <= example_score <= 1


# Original notebook index 117; execution_count=123
def batch_context_fitness(
    graph,
    selections,
    weights=FITNESS_WEIGHTS
):

    selections = np.asarray(
        selections, dtype=int
    )

    k = selections.shape[1]

    relevance = graph["relevance"][
        selections
    ].mean(axis=1)

    quality = graph["quality"][
        selections
    ].mean(axis=1)

    labels = graph["labels"][selections]

    contrastive = binary_entropy(
        labels.mean(axis=1)
    )

    if k > 1:

        diversity_values = graph["diversity"][
            selections[:, :, None],
            selections[:, None, :]
        ]

        diversity = (
            diversity_values.sum(axis=(1, 2))
            / (k * (k - 1))
        )

    else:

        diversity = np.zeros(len(selections))

    scores = (
        weights["relevance"] * relevance
        + weights["diversity"] * diversity
        + weights["quality"] * quality
        + weights["contrastive"] * contrastive
    )

    return scores


rng = np.random.default_rng(SEED)

test_selections = np.array([
    rng.choice(50, CONTEXT_K, replace=False)
    for _ in range(20)
])

batch_scores = batch_context_fitness(
    example_graph,
    test_selections
)

individual_scores = np.array([
    context_fitness(example_graph, selection)
    for selection in test_selections
])

np.testing.assert_allclose(
    batch_scores,
    individual_scores
)

print("PASS: Batch and individual fitness scores agree.")


# Original notebook index 118; execution_count=124
def select_top10(graph, k=CONTEXT_K):

    return np.argsort(
        -graph["relevance"],
        kind="stable"
    )[:k]


def select_random(
    graph,
    k=CONTEXT_K,
    seed=SEED
):

    rng = np.random.default_rng(seed)

    return rng.choice(
        len(graph["labels"]),
        size=k,
        replace=False
    )


def select_random_search(
    graph,
    k=CONTEXT_K,
    budget=300,
    seed=SEED,
    weights=FITNESS_WEIGHTS
):

    rng = np.random.default_rng(seed)

    selections = np.array([

        rng.choice(
            len(graph["labels"]),
            size=k,
            replace=False
        )

        for _ in range(budget)
    ])

    scores = batch_context_fitness(
        graph,
        selections,
        weights
    )

    return selections[np.argmax(scores)]


print("Top-10, Random-10 and Random Search initialized.")


# Original notebook index 119; execution_count=125
def extension_scores(
    graph,
    selected,
    weights=FITNESS_WEIGHTS
):

    n = len(graph["labels"])

    selected = np.asarray(
        selected, dtype=int
    )

    m = len(selected)
    new_size = m + 1

    relevance = (
        graph["relevance"][selected].sum()
        + graph["relevance"]
    ) / new_size

    quality = (
        graph["quality"][selected].sum()
        + graph["quality"]
    ) / new_size

    success_fraction = (
        graph["labels"][selected].sum()
        + graph["labels"]
    ) / new_size

    contrastive = binary_entropy(
        success_fraction
    )

    if m > 0:

        existing_pair_sum = graph["diversity"][
            np.ix_(selected, selected)
        ].sum()

        new_pair_sum = (
            2 * graph["diversity"][selected].sum(axis=0)
        )

        diversity = (
            existing_pair_sum + new_pair_sum
        ) / (new_size * (new_size - 1))

    else:

        diversity = np.zeros(n)

    return (
        weights["relevance"] * relevance
        + weights["diversity"] * diversity
        + weights["quality"] * quality
        + weights["contrastive"] * contrastive
    )


def select_greedy(
    graph,
    k=CONTEXT_K,
    weights=FITNESS_WEIGHTS
):

    selected = []

    for _ in range(k):

        scores = extension_scores(
            graph,
            selected,
            weights
        )

        scores[selected] = -np.inf

        next_node = int(np.argmax(scores))

        selected.append(next_node)

    return np.asarray(selected)


greedy_selection = select_greedy(
    example_graph
)

print("Greedy selection:", greedy_selection)

print(
    "Greedy fitness:",
    context_fitness(
        example_graph,
        greedy_selection
    )
)


# Original notebook index 120; execution_count=126
def select_mmr(
    graph,
    k=CONTEXT_K,
    lambda_relevance=0.7
):

    selected = []

    n = len(graph["labels"])

    pairwise_similarity = (
        1 - graph["diversity"]
    )

    for _ in range(k):

        if not selected:

            redundancy = np.zeros(n)

        else:

            redundancy = pairwise_similarity[
                selected
            ].max(axis=0)

        scores = (
            lambda_relevance
            * graph["relevance"]

            - (1 - lambda_relevance)
            * redundancy
        )

        scores[selected] = -np.inf

        selected.append(
            int(np.argmax(scores))
        )

    return np.asarray(selected)


print("MMR context selector initialized.")


# Original notebook index 121; execution_count=127
def select_aco(
    graph,
    config=ACO_CONFIG,
    weights=FITNESS_WEIGHTS,
    seed=SEED,
    use_pheromone=True
):

    rng = np.random.default_rng(seed)

    n = len(graph["labels"])
    k = config["context_k"]

    ants = config["n_ants"]
    iterations = config["n_iterations"]

    alpha = config["alpha"]
    beta = config["beta"]

    # Edge pheromones encode promising
    # combinations of historical peers.
    pheromone = np.ones((n, n), dtype=float)

    best_selection = None
    best_score = -np.inf

    history = []

    for iteration in range(iterations):

        solutions = np.empty(
            (ants, k), dtype=int
        )

        selected_mask = np.zeros(
            (ants, n), dtype=bool
        )

        relevance_sum = np.zeros(ants)
        quality_sum = np.zeros(ants)
        label_sum = np.zeros(ants)

        pair_sum = np.zeros(ants)

        diversity_to_selected = np.zeros(
            (ants, n)
        )

        pheromone_sum = np.zeros(
            (ants, n)
        )

        for step in range(k):

            size = step + 1

            relevance = (
                relevance_sum[:, None]
                + graph["relevance"][None, :]
            ) / size

            quality = (
                quality_sum[:, None]
                + graph["quality"][None, :]
            ) / size

            class_fraction = (
                label_sum[:, None]
                + graph["labels"][None, :]
            ) / size

            contrastive = binary_entropy(
                class_fraction
            )

            if step == 0:

                diversity = np.zeros(
                    (ants, n)
                )

                tau = np.ones(
                    (ants, n)
                )

            else:

                diversity = (
                    pair_sum[:, None]
                    + 2 * diversity_to_selected
                ) / (size * (size - 1))

                tau = pheromone_sum / step

            heuristic = (
                weights["relevance"] * relevance
                + weights["diversity"] * diversity
                + weights["quality"] * quality
                + weights["contrastive"] * contrastive
            )

            heuristic = np.maximum(
                heuristic, 1e-12
            )

            if use_pheromone:

                probabilities = (
                    tau ** alpha
                    * heuristic ** beta
                )

            else:

                probabilities = (
                    heuristic ** beta
                )

            probabilities[selected_mask] = 0

            probabilities /= probabilities.sum(
                axis=1, keepdims=True
            )

            cumulative = np.cumsum(
                probabilities,
                axis=1
            )

            cumulative[:, -1] = 1.0

            random_values = rng.random(
                ants
            )[:, None]

            chosen = (
                cumulative <= random_values
            ).sum(axis=1)

            chosen = np.minimum(
                chosen, n - 1
            )

            rows = np.arange(ants)

            assert not selected_mask[
                rows, chosen
            ].any()

            solutions[:, step] = chosen

            pair_sum += (
                2 * diversity_to_selected[
                    rows, chosen
                ]
            )

            relevance_sum += (
                graph["relevance"][chosen]
            )

            quality_sum += (
                graph["quality"][chosen]
            )

            label_sum += (
                graph["labels"][chosen]
            )

            diversity_to_selected += (
                graph["diversity"][chosen]
            )

            pheromone_sum += (
                pheromone[chosen]
            )

            selected_mask[rows, chosen] = True

        scores = batch_context_fitness(
            graph,
            solutions,
            weights
        )

        iteration_best_index = int(
            np.argmax(scores)
        )

        iteration_best_score = float(
            scores[iteration_best_index]
        )

        if iteration_best_score > best_score:

            best_score = iteration_best_score

            best_selection = solutions[
                iteration_best_index
            ].copy()

        if use_pheromone:

            # Pheromone evaporation.
            pheromone *= (
                1 - config["evaporation"]
            )

            elite_indices = np.argsort(
                scores
            )[-config["elite_ants"]:]

            # Reinforce successful co-selection edges.
            for ant_index in elite_indices:

                selected = solutions[ant_index]

                reinforcement = (
                    config["deposit"]
                    * scores[ant_index]
                )

                pheromone[
                    np.ix_(selected, selected)
                ] += reinforcement

            pheromone = np.clip(
                pheromone,
                config["tau_min"],
                config["tau_max"]
            )

            np.fill_diagonal(
                pheromone, 1.0
            )

        history.append({
            "iteration": iteration + 1,
            "iteration_best": iteration_best_score,
            "global_best": best_score,
            "mean_fitness": float(scores.mean())
        })

    assert len(best_selection) == k

    assert len(np.unique(best_selection)) == k

    return (
        best_selection,
        best_score,
        pd.DataFrame(history)
    )


print("Context-selection ACO initialized.")


# Original notebook index 122; execution_count=128
start = time.perf_counter()

aco_selection, aco_score, convergence = select_aco(
    example_graph,
    seed=SEED
)

print("Query:", example_id)

print("Selected candidate indices:")
print(aco_selection)

print("\nACO fitness:", round(aco_score, 6))

print(
    "\nFitness components:",
    context_components(
        example_graph,
        aco_selection
    )
)

print(
    "\nElapsed seconds:",
    round(time.perf_counter() - start, 4)
)

display(convergence)

assert np.isclose(
    aco_score,
    context_fitness(
        example_graph,
        aco_selection
    )
)

assert convergence["global_best"].diff().dropna().ge(
    -1e-12
).all()

print("\nPASS: ACO integrity checks.")


# Original notebook index 123; execution_count=129
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.plot(
    convergence["iteration"],
    convergence["global_best"],
    marker="o",
    label="Global best"
)

plt.plot(
    convergence["iteration"],
    convergence["iteration_best"],
    alpha=0.7,
    label="Iteration best"
)

plt.plot(
    convergence["iteration"],
    convergence["mean_fitness"],
    linestyle="--",
    label="Mean ant fitness"
)

plt.xlabel("Iteration")
plt.ylabel("Fitness")
plt.title("ACO Context Selection Convergence")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()


# Original notebook index 124; execution_count=131
def run_context_selector(
    method,
    graph,
    seed=SEED
):

    budget = (
        ACO_CONFIG["n_ants"]
        * ACO_CONFIG["n_iterations"]
    )

    if method == "Top10":

        return select_top10(graph)

    elif method == "Random10":

        return select_random(
            graph, seed=seed
        )

    elif method == "Greedy":

        return select_greedy(graph)

    elif method == "MMR":

        return select_mmr(graph)

    elif method == "RandomSearch":

        return select_random_search(
            graph,
            budget=budget,
            seed=seed
        )

    elif method == "ACO":

        selected, _, _ = select_aco(
            graph,
            seed=seed
        )

        return selected

    elif method == "ACO_NoPheromone":

        selected, _, _ = select_aco(
            graph,
            seed=seed,
            use_pheromone=False
        )

        return selected

    else:

        raise ValueError(
            f"Unknown method: {method}"
        )


SELECTION_METHODS = [
    "Top10",
    "Random10",
    "Greedy",
    "MMR",
    "RandomSearch",
    "ACO",
    "ACO_NoPheromone"
]

print("Total selection methods:", len(SELECTION_METHODS))


# Original notebook index 125; execution_count=132
pilot_query_ids = sorted(
    candidate_graphs.keys()
)[:10]

pilot_results = []

for query_id in pilot_query_ids:

    graph = candidate_graphs[query_id]

    for method in SELECTION_METHODS:

        selected = run_context_selector(
            method,
            graph,
            seed=SEED
        )

        assert len(selected) == CONTEXT_K

        assert len(np.unique(selected)) == CONTEXT_K

        components = context_components(
            graph,
            selected
        )

        labels = graph["labels"][selected]

        pilot_results.append({
            "query_id": query_id,
            "method": method,
            "fitness": context_fitness(
                graph, selected
            ),
            "selected_failures": int(
                (labels == 0).sum()
            ),
            **components
        })

pilot_results_df = pd.DataFrame(
    pilot_results
)

display(
    pilot_results_df.groupby("method")[
        [
            "fitness",
            "relevance",
            "diversity",
            "quality",
            "contrastive",
            "selected_failures"
        ]
    ].mean().round(4)
)

print("Pilot contexts:", len(pilot_results_df))


# Original notebook index 126; execution_count=133
from tqdm.auto import tqdm

optimization_records = []

selected_context_records = []

optimization_start = time.perf_counter()

for query_number, (
    query_id, graph
) in enumerate(
    tqdm(candidate_graphs.items())
):

    query_seed = SEED + query_number

    for method in SELECTION_METHODS:

        start = time.perf_counter()

        selected = run_context_selector(
            method,
            graph,
            seed=query_seed
        )

        elapsed = time.perf_counter() - start

        assert len(selected) == CONTEXT_K
        assert len(np.unique(selected)) == CONTEXT_K

        components = context_components(
            graph,
            selected
        )

        selected_labels = graph["labels"][selected]

        optimization_records.append({

            "query_id": query_id,

            "method": method,

            "fitness": context_fitness(
                graph,
                selected
            ),

            "success_peers": int(
                (selected_labels == 1).sum()
            ),

            "failure_peers": int(
                (selected_labels == 0).sum()
            ),

            "runtime_seconds": elapsed,

            **components
        })

        # Standardize presentation order by
        # original relevance rank.
        # Do not let different ordering policies
        # confound the later LLM comparison.

        selected = selected[
            np.argsort(
                graph["ranks"][selected]
            )
        ]

        for position, index in enumerate(
            selected, start=1
        ):

            selected_context_records.append({

                "query_id": query_id,

                "method": method,

                "context_position": position,

                "candidate_id":
                    graph["candidate_ids"][index],

                "candidate_label":
                    int(graph["labels"][index]),

                "original_rank":
                    int(graph["ranks"][index]),

                "relevance":
                    float(graph["relevance"][index]),

                "quality":
                    float(graph["quality"][index])
            })

optimization_results = pd.DataFrame(
    optimization_records
)

selected_contexts = pd.DataFrame(
    selected_context_records
)

print("\nOptimization completed.")

print(
    "Context evaluations:",
    len(optimization_results)
)

print(
    "Selected peer records:",
    len(selected_contexts)
)

print(
    "Elapsed seconds:",
    round(time.perf_counter() - optimization_start, 2)
)

optimization_results.to_csv(
    OPTIMIZATION_DIR / "optimization_results.csv",
    index=False
)

selected_contexts.to_csv(
    OPTIMIZATION_DIR / "selected_contexts.csv",
    index=False
)


# Original notebook index 127; execution_count=134
optimization_results["both_classes"] = (
    optimization_results["failure_peers"].gt(0)
    & optimization_results["success_peers"].gt(0)
)

optimization_summary = (
    optimization_results.groupby("method")
    .agg(

        mean_fitness=(
            "fitness", "mean"
        ),

        std_fitness=(
            "fitness", "std"
        ),

        relevance=(
            "relevance", "mean"
        ),

        diversity=(
            "diversity", "mean"
        ),

        quality=(
            "quality", "mean"
        ),

        contrastive=(
            "contrastive", "mean"
        ),

        mean_failed_peers=(
            "failure_peers", "mean"
        ),

        both_classes_pct=(
            "both_classes", "mean"
        ),

        mean_runtime_seconds=(
            "runtime_seconds", "mean"
        )
    )
    .reset_index()
)

optimization_summary["both_classes_pct"] *= 100

display(
    optimization_summary.sort_values(
        "mean_fitness",
        ascending=False
    ).round(4)
)

optimization_summary.to_csv(
    OPTIMIZATION_DIR / "optimization_summary.csv",
    index=False
)


# Original notebook index 128; execution_count=135
fitness_comparison = optimization_results.pivot(
    index="query_id",
    columns="method",
    values="fitness"
)

comparison_records = []

for method in SELECTION_METHODS:

    if method == "ACO":
        continue

    differences = (
        fitness_comparison["ACO"]
        - fitness_comparison[method]
    )

    comparison_records.append({

        "comparison": f"ACO vs {method}",

        "mean_fitness_difference":
            differences.mean(),

        "median_difference":
            differences.median(),

        "aco_wins":
            int((differences > 1e-8).sum()),

        "ties":
            int((differences.abs() <= 1e-8).sum()),

        "aco_losses":
            int((differences < -1e-8).sum())
    })

aco_comparison = pd.DataFrame(
    comparison_records
)

display(aco_comparison.round(6))

aco_comparison.to_csv(
    OPTIMIZATION_DIR / "aco_comparison.csv",
    index=False
)


# Original notebook index 129; execution_count=136
plot_data = optimization_summary.sort_values(
    "mean_fitness"
)

plt.figure(figsize=(10, 5))

plt.barh(
    plot_data["method"],
    plot_data["mean_fitness"]
)

for i, score in enumerate(
    plot_data["mean_fitness"]
):

    plt.text(
        score + 0.005,
        i,
        f"{score:.4f}",
        va="center"
    )

plt.xlim(0, 1.1)
plt.xlabel("Mean context fitness")
plt.title("Context Selection Optimization Comparison")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OPTIMIZATION_DIR / "fitness_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Original notebook index 130; execution_count=137
component_columns = [
    "relevance",
    "diversity",
    "quality",
    "contrastive"
]

optimization_summary.set_index(
    "method"
)[component_columns].plot(
    kind="bar",
    figsize=(14, 6)
)

plt.ylabel("Mean objective score")
plt.title("Multi-Objective Context Selection")
plt.ylim(0, 1.1)
plt.xticks(rotation=30, ha="right")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OPTIMIZATION_DIR / "objective_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Original notebook index 131; execution_count=138
group_counts = selected_contexts.groupby(
    ["query_id", "method"]
).size()

assert group_counts.eq(CONTEXT_K).all()

assert not selected_contexts.duplicated(
    [
        "query_id",
        "method",
        "candidate_id"
    ]
).any()

assert set(
    selected_contexts["candidate_id"]
).issubset(train_ids)

assert set(
    selected_contexts["query_id"]
).issubset(test_ids)

assert (
    selected_contexts["query_id"]
    != selected_contexts["candidate_id"]
).all()

# Verify that each selected company was
# present in its original Top-50 candidate pool.

candidate_membership = selected_contexts.merge(

    candidates_df[
        [
            "query_id",
            "candidate_id",
            "query_prediction_date",
            "candidate_outcome_date",
            "candidate_outcome_deadline"
        ]
    ],

    on=["query_id", "candidate_id"],

    how="left",

    validate="many_to_one",

    indicator=True
)

assert candidate_membership["_merge"].eq(
    "both"
).all()

assert (
    candidate_membership["candidate_outcome_date"]
    < candidate_membership["query_prediction_date"]
).all()

assert (
    candidate_membership["candidate_outcome_deadline"]
    < candidate_membership["query_prediction_date"]
).all()

assert optimization_results["fitness"].between(
    -1e-8, 1 + 1e-8
).all()

print("PASS: 10 peers per context")

print("PASS: No duplicate selected peers")

print("PASS: Historical training peers only")

print("PASS: No self-retrieval")

print("PASS: Original Top-50 candidate membership")

print("PASS: Recorded temporal restrictions")

print("PASS: Valid fitness scores")

print("\nAll context optimization integrity checks passed.")


# Original notebook index 132; execution_count=139
def remove_objective(
    weights,
    objective
):

    new_weights = weights.copy()

    new_weights[objective] = 0.0

    total = sum(new_weights.values())

    return {
        name: value / total
        for name, value in new_weights.items()
    }


ABLATION_CONFIGS = {

    "ACO_Full":
        FITNESS_WEIGHTS.copy(),

    "ACO_NoRelevance":
        remove_objective(
            FITNESS_WEIGHTS,
            "relevance"
        ),

    "ACO_NoDiversity":
        remove_objective(
            FITNESS_WEIGHTS,
            "diversity"
        ),

    "ACO_NoQuality":
        remove_objective(
            FITNESS_WEIGHTS,
            "quality"
        ),

    "ACO_NoContrastive":
        remove_objective(
            FITNESS_WEIGHTS,
            "contrastive"
        )
}

display(
    pd.DataFrame(ABLATION_CONFIGS).T.round(4)
)


# Original notebook index 133; execution_count=140
ablation_records = []

ablation_context_records = []

for query_number, (
    query_id, graph
) in enumerate(
    tqdm(candidate_graphs.items())
):

    query_seed = SEED + query_number

    for name, weights in ABLATION_CONFIGS.items():

        selected, score, _ = select_aco(

            graph,

            weights=weights,

            seed=query_seed
        )

        components = context_components(
            graph, selected
        )

        labels = graph["labels"][selected]

        ablation_records.append({

            "query_id": query_id,

            "configuration": name,

            "optimized_objective_fitness": score,

            # Evaluate all variants under the
            # same full objective for comparison.
            "common_fitness": context_fitness(
                graph,
                selected,
                FITNESS_WEIGHTS
            ),

            "failed_peers": int(
                (labels == 0).sum()
            ),

            **components
        })

        selected = selected[
            np.argsort(graph["ranks"][selected])
        ]

        for position, index in enumerate(
            selected, start=1
        ):

            ablation_context_records.append({

                "query_id": query_id,

                "configuration": name,

                "context_position": position,

                "candidate_id":
                    graph["candidate_ids"][index],

                "candidate_label":
                    int(graph["labels"][index]),

                "original_rank":
                    int(graph["ranks"][index])
            })

ablation_results = pd.DataFrame(
    ablation_records
)

ablation_contexts = pd.DataFrame(
    ablation_context_records
)

ablation_results.to_csv(
    OPTIMIZATION_DIR / "ablation_results.csv",
    index=False
)

ablation_contexts.to_csv(
    OPTIMIZATION_DIR / "ablation_contexts.csv",
    index=False
)

display(

    ablation_results.groupby("configuration")[
        [
            "common_fitness",
            "relevance",
            "diversity",
            "quality",
            "contrastive",
            "failed_peers"
        ]
    ].mean().round(4)
)

print("Ablation experiments:", len(ablation_results))
