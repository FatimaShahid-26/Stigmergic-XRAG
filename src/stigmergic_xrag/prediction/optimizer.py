"""Live adapter for the original revised research optimizer.
The numerical primitives below are copied unchanged from development_algorithms.py.
"""
import time
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances

FITNESS_WEIGHTS = {"relevance": .40, "diversity": .20, "quality": .15, "contrastive": .25}
CONTEXT_K = 10

def binary_entropy(p):

    p = np.asarray(p, dtype=float)

    safe_p = np.clip(
        p,
        1e-12,
        1 - 1e-12
    )

    entropy = (
        -safe_p * np.log2(safe_p)
        - (1 - safe_p) * np.log2(1 - safe_p)
    )

    return np.where(
        (p == 0) | (p == 1),
        0.0,
        entropy
    )

def development_context_components(
    graph,
    selected
):

    selected = np.asarray(
        selected,
        dtype=int
    )

    n = len(selected)

    relevance = float(
        graph["relevance"][selected].mean()
    )

    quality = float(
        graph["quality"][selected].mean()
    )

    if n > 1:

        pairwise = graph["diversity"][
            np.ix_(selected, selected)
        ]

        diversity = float(
            pairwise.sum() / (n * (n - 1))
        )

    else:

        diversity = 0.0

    success_fraction = float(
        graph["labels"][selected].mean()
    )

    contrastive = float(
        binary_entropy(success_fraction)
    )

    return {
        "relevance": relevance,
        "diversity": diversity,
        "quality": quality,
        "contrastive": contrastive
    }

def development_context_fitness(
    graph,
    selected,
    weights=None
):

    if weights is None:

        weights = FITNESS_WEIGHTS

    components = development_context_components(
        graph,
        selected
    )

    return sum(

        weights[key] * components[key]

        for key in weights
    )

def run_development_aco(
    graph,
    config,
    seed
):

    rng = np.random.default_rng(seed)

    n = len(graph["candidate_ids"])

    n_ants = config["n_ants"]
    n_iterations = config["n_iterations"]
    k = config["context_k"]

    alpha = config["alpha"]
    beta = config["beta"]

    evaporation = config["evaporation"]
    elite_ants = config["elite_ants"]

    relevance = graph["relevance"]
    quality = graph["quality"]
    labels = graph["labels"]
    diversity = graph["diversity"]

    w = FITNESS_WEIGHTS

    pheromone = np.ones(
        (n, n),
        dtype=float
    )

    ant_rows = np.arange(n_ants)

    best_fitness = -np.inf

    best_selection = None

    convergence = []

    start_time = time.perf_counter()

    for iteration in range(n_iterations):

        selected = np.zeros(
            (n_ants, k),
            dtype=int
        )

        used = np.zeros(
            (n_ants, n),
            dtype=bool
        )

        relevance_sum = np.zeros(n_ants)

        quality_sum = np.zeros(n_ants)

        success_sum = np.zeros(n_ants)

        diversity_sum = np.zeros(n_ants)

        for step in range(k):

            next_size = step + 1

            next_relevance = (

                relevance_sum[:, None]
                + relevance[None, :]

            ) / next_size

            next_quality = (

                quality_sum[:, None]
                + quality[None, :]

            ) / next_size

            next_success_fraction = (

                success_sum[:, None]
                + labels[None, :]

            ) / next_size

            next_contrastive = binary_entropy(
                next_success_fraction
            )

            if step > 0:

                previous = selected[:, :step]

                added_diversity = diversity[
                    previous
                ].sum(axis=1)

                next_diversity = (

                    diversity_sum[:, None]
                    + added_diversity

                ) / (
                    next_size * (next_size - 1) / 2
                )

                pheromone_strength = pheromone[
                    previous
                ].mean(axis=1)

            else:

                added_diversity = np.zeros(
                    (n_ants, n)
                )

                next_diversity = np.zeros(
                    (n_ants, n)
                )

                pheromone_strength = np.ones(
                    (n_ants, n)
                )

            heuristic = (

                w["relevance"] * next_relevance

                + w["quality"] * next_quality

                + w["diversity"] * next_diversity

                + w["contrastive"] * next_contrastive
            )

            desirability = (

                pheromone_strength ** alpha

                * np.maximum(
                    heuristic,
                    1e-12
                ) ** beta
            )

            desirability[used] = 0.0

            probabilities = (
                desirability
                / desirability.sum(
                    axis=1,
                    keepdims=True
                )
            )

            cumulative = np.cumsum(
                probabilities,
                axis=1
            )

            random_values = rng.random(
                n_ants
            )

            choices = (

                cumulative
                < random_values[:, None]

            ).sum(axis=1)

            choices = np.minimum(
                choices,
                n - 1
            )

            # Numerical safety fallback.

            for ant in range(n_ants):

                if used[ant, choices[ant]]:

                    available = np.flatnonzero(
                        ~used[ant]
                    )

                    choices[ant] = available[-1]

            selected[:, step] = choices

            used[ant_rows, choices] = True

            relevance_sum += relevance[choices]

            quality_sum += quality[choices]

            success_sum += labels[choices]

            diversity_sum += added_diversity[
                ant_rows,
                choices
            ]

        fitness_scores = (

            w["relevance"] * relevance_sum / k

            + w["quality"] * quality_sum / k

            + w["diversity"] * diversity_sum
            / (k * (k - 1) / 2)

            + w["contrastive"] * binary_entropy(
                success_sum / k
            )
        )

        iteration_best = int(
            np.argmax(fitness_scores)
        )

        if (
            fitness_scores[iteration_best]
            > best_fitness
        ):

            best_fitness = float(
                fitness_scores[iteration_best]
            )

            best_selection = selected[
                iteration_best
            ].copy()

        pheromone *= 1 - evaporation

        elite_indices = np.argsort(
            fitness_scores
        )[-elite_ants:]

        for elite in elite_indices:

            subset = selected[elite]

            deposit = (
                config["deposit"]
                * fitness_scores[elite]
            )

            pheromone[
                np.ix_(subset, subset)
            ] += deposit

        pheromone = np.clip(

            pheromone,

            config["tau_min"],

            config["tau_max"]
        )

        convergence.append(best_fitness)

    runtime = (
        time.perf_counter() - start_time
    )

    assert len(best_selection) == k

    assert len(set(best_selection)) == k

    verified_fitness = development_context_fitness(
        graph,
        best_selection
    )

    assert np.isclose(
        verified_fitness,
        best_fitness,
        atol=1e-10
    )

    assert np.all(
        np.diff(convergence) >= -1e-12
    )

    return {
        "selected": best_selection,

        "fitness": best_fitness,

        "convergence": convergence,

        "runtime_seconds": runtime,

        "solutions_evaluated":
            n_ants * n_iterations
    }

def development_greedy(graph):

    selected = []

    available = list(
        range(len(graph["candidate_ids"]))
    )

    for step in range(CONTEXT_K):

        best_candidate = max(
            available,
            key=lambda candidate:
                development_context_fitness(
                    graph,
                    selected + [candidate]
                )
        )

        selected.append(best_candidate)

        available.remove(best_candidate)

    return {
        "selected": np.array(selected),

        "fitness": development_context_fitness(
            graph,
            selected
        )
    }

@dataclass
class OptimizationResult:
    peers: pd.DataFrame
    fitness: float
    components: dict
    convergence: list
    runtime_seconds: float
    solutions_evaluated: int
    seed: int

    def summary(self):
        return {"fitness": self.fitness, **self.components,
                "success_peers": int(self.peers.label.eq(1).sum()),
                "failure_peers": int(self.peers.label.eq(0).sum()),
                "runtime_seconds": self.runtime_seconds,
                "solutions_evaluated": self.solutions_evaluated,
                "seed": self.seed}

class StigmergicOptimizer:
    def __init__(self, artifacts):
        self.config = dict(artifacts.manifest["aco_config"])
        if artifacts.manifest["fitness_weights"] != FITNESS_WEIGHTS:
            raise ValueError("Unexpected fitness weights")
        expected = dict(n_ants=30, n_iterations=50, alpha=4., beta=10., evaporation=.2, deposit=1., elite_ants=3, tau_min=.05, tau_max=5., context_k=10, seed=42)
        if self.config != expected:
            raise ValueError("Unexpected revised optimizer configuration")

    def optimize(self, retrieval, seed=None):
        candidates = retrieval.candidates.reset_index(drop=True)
        x = np.asarray(retrieval.candidate_features, dtype=float)
        if len(candidates) != 50 or x.shape != (50, 8) or not np.isfinite(x).all():
            raise ValueError("Expected 50 aligned candidate feature vectors")
        if not candidates.company_id.is_unique or not candidates.label.isin([0, 1]).all():
            raise ValueError("Invalid candidate identities or labels")
        if not np.array_equal(candidates.candidate_rank.to_numpy(), np.arange(1, 51)):
            raise ValueError("Candidate ranks must be ordered 1 to 50")
        pairwise = euclidean_distances(x)
        diversity = pairwise / (1 + pairwise)
        np.fill_diagonal(diversity, 0.)
        graph = {"candidate_ids": candidates.company_id.to_numpy(),
                 "labels": candidates.label.to_numpy(dtype=int),
                 "relevance": candidates.relevance.to_numpy(dtype=float),
                 "quality": candidates.evidence_quality.to_numpy(dtype=float),
                 "diversity": diversity}
        for key in ("relevance", "quality", "diversity"):
            if not np.isfinite(graph[key]).all() or not ((graph[key]>=0)&(graph[key]<=1)).all():
                raise ValueError(f"Invalid {key}")
        seed = int(self.config["seed"] if seed is None else seed)
        result = run_development_aco(graph, self.config, seed)
        selected = np.sort(result["selected"])
        peers = candidates.iloc[selected].copy().reset_index(drop=True)
        peers.insert(0, "evidence_id", [f"E{i:02d}" for i in range(1,11)])
        peers.insert(0, "context_position", np.arange(1,11))
        components = development_context_components(graph, selected)
        return OptimizationResult(peers, float(development_context_fitness(graph, selected)), components,
                                  result["convergence"], result["runtime_seconds"], result["solutions_evaluated"], seed)
