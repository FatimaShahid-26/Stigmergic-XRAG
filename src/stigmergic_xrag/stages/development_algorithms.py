"""Reconstructed development ACO, fitness, local search, predictive relevance and voting primitives.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 221; execution_count=36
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


# Original notebook index 222; execution_count=37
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


# Original notebook index 231; execution_count=45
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

def development_random_search(
    graph,
    budget,
    seed
):

    rng = np.random.default_rng(seed)

    n = len(graph["candidate_ids"])

    k = CONTEXT_K

    random_values = rng.random(
        (budget, n)
    )

    selections = np.argpartition(
        random_values,
        kth=k-1,
        axis=1
    )[:, :k]

    relevance = (
        graph["relevance"][selections]
        .mean(axis=1)
    )

    quality = (
        graph["quality"][selections]
        .mean(axis=1)
    )

    diversity = graph["diversity"][
        selections[:, :, None],
        selections[:, None, :]
    ].sum(axis=(1, 2)) / (k * (k - 1))

    contrastive = binary_entropy(
        graph["labels"][selections].mean(axis=1)
    )

    fitness = (
        FITNESS_WEIGHTS["relevance"] * relevance
        + FITNESS_WEIGHTS["quality"] * quality
        + FITNESS_WEIGHTS["diversity"] * diversity
        + FITNESS_WEIGHTS["contrastive"] * contrastive
    )

    best = int(np.argmax(fitness))

    return {
        "selected": selections[best],

        "fitness": float(fitness[best])
    }


# Original notebook index 250; execution_count=63
def development_batch_fitness(
    graph,
    selections,
    weights=None
):

    if weights is None:
        weights = FITNESS_WEIGHTS

    selections = np.asarray(
        selections,
        dtype=int
    )

    k = selections.shape[1]

    relevance = (
        graph["relevance"][selections]
        .mean(axis=1)
    )

    quality = (
        graph["quality"][selections]
        .mean(axis=1)
    )

    diversity = graph["diversity"][
        selections[:, :, None],
        selections[:, None, :]
    ].sum(axis=(1, 2)) / (
        k * (k - 1)
    )

    contrastive = binary_entropy(
        graph["labels"][selections]
        .mean(axis=1)
    )

    return (
        weights["relevance"] * relevance

        + weights["diversity"] * diversity

        + weights["quality"] * quality

        + weights["contrastive"] * contrastive
    )


# Original notebook index 251; execution_count=64
LOCAL_SEARCH_MAX_ROUNDS = 10

def development_local_search(
    graph,
    initial_selection,
    max_rounds=LOCAL_SEARCH_MAX_ROUNDS
):

    selected = np.array(
        initial_selection,
        dtype=int
    ).copy()

    n = len(graph["candidate_ids"])

    k = len(selected)

    initial_fitness = (
        development_context_fitness(
            graph,
            selected
        )
    )

    current_fitness = initial_fitness

    evaluations = 0

    accepted_swaps = 0

    history = [current_fitness]

    for round_index in range(max_rounds):

        unselected = np.setdiff1d(
            np.arange(n),
            selected
        )

        positions = np.repeat(
            np.arange(k),
            len(unselected)
        )

        replacements = np.tile(
            unselected,
            k
        )

        neighbors = np.tile(
            selected,
            (len(positions), 1)
        )

        neighbors[
            np.arange(len(positions)),
            positions
        ] = replacements

        scores = development_batch_fitness(
            graph,
            neighbors
        )

        evaluations += len(scores)

        best_index = int(
            np.argmax(scores)
        )

        best_score = float(
            scores[best_index]
        )

        if best_score <= current_fitness + 1e-10:

            break

        selected = neighbors[
            best_index
        ].copy()

        current_fitness = best_score

        accepted_swaps += 1

        history.append(current_fitness)

    assert len(selected) == k

    assert len(set(selected)) == k

    assert current_fitness >= (
        initial_fitness - 1e-10
    )

    return {
        "selected": selected,
        "initial_fitness": initial_fitness,
        "fitness": current_fitness,
        "fitness_gain": (
            current_fitness - initial_fitness
        ),
        "accepted_swaps": accepted_swaps,
        "local_evaluations": evaluations,
        "history": history
    }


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


# Original notebook index 270; execution_count=87
def build_predictive_graph(graph, weight):

    modified_graph = graph.copy()

    modified_graph["relevance"] = (
        (1 - weight) * graph["relevance"]
        + weight * graph["predictive_relevance"]
    )

    return modified_graph
