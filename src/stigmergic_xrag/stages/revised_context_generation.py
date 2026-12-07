"""Revised candidate pools, six context-selection variants and integrity checks.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 290; execution_count=104
expanded_graphs = {}
revised_graphs = {}

candidate_audit_records = []
revised_candidate_records = []

for query_index, query in tqdm(
    revised_test.iterrows(),
    total=len(revised_test)
):

    query_id = query["company_id"]

    query_features = X_revised_test[
        query_index
    ]

    differences = (
        X_revised_train - query_features
    )

    standard_distance = np.sqrt(
        np.sum(differences**2, axis=1)
    )

    predictive_distance = np.sqrt(
        len(ORIGINAL_FEATURES)
        * np.sum(
            revised_feature_weights
            * differences**2,
            axis=1
        )
    )

    standard_similarity = (
        1 / (1 + standard_distance)
    )

    predictive_similarity = (
        1 / (1 + predictive_distance)
    )

    mixed_similarity = (
        0.75 * standard_similarity
        + 0.25 * predictive_similarity
    )

    for pool_name, ranking_score in [

        ("Expanded_Euclidean",
         standard_similarity),

        ("Revised_Predictive",
         mixed_similarity)
    ]:

        indices = np.argsort(
            -ranking_score,
            kind="stable"
        )[:CANDIDATE_K]

        candidates = revised_train.iloc[
            indices
        ]

        candidate_ids = candidates[
            "company_id"
        ].to_numpy()

        assert (
            candidates["outcome_date"]
            < query["prediction_date"]
        ).all()

        pairwise = euclidean_distances(
            X_revised_train[indices]
        )

        diversity = pairwise / (1 + pairwise)

        np.fill_diagonal(
            diversity,
            0.0
        )

        quality = quality_lookup.loc[
            candidate_ids,
            [
                "funding_amount_coverage",
                "valid_age_indicator"
            ]
        ].mean(axis=1).to_numpy(dtype=float)

        graph = {
            "query_id": query_id,

            "candidate_ids": candidate_ids,

            "labels": candidates[
                "label"
            ].to_numpy(dtype=int),

            "relevance":
                standard_similarity[indices],

            "predictive_relevance":
                predictive_similarity[indices],

            "quality": quality,

            "diversity": diversity
        }

        assert len(set(candidate_ids)) == 50

        for field in [
            "relevance",
            "predictive_relevance",
            "quality",
            "diversity"
        ]:
            assert np.isfinite(graph[field]).all()

        if pool_name == "Expanded_Euclidean":

            expanded_graphs[query_id] = graph

        else:

            revised_graphs[query_id] = graph

        for rank, train_index in enumerate(
            indices,
            start=1
        ):

            candidate = revised_train.iloc[
                train_index
            ]

            revised_candidate_records.append({
                "query_id": query_id,
                "pool": pool_name,
                "candidate_rank": rank,
                "candidate_id":
                    candidate["company_id"],
                "candidate_label":
                    int(candidate["label"]),
                "candidate_outcome_date":
                    candidate["outcome_date"],
                "standard_similarity":
                    standard_similarity[train_index],
                "predictive_similarity":
                    predictive_similarity[train_index],
                "ranking_score":
                    ranking_score[train_index]
            })

    original_graph = expanded_graphs[query_id]
    new_graph = revised_graphs[query_id]

    overlap = len(
        set(original_graph["candidate_ids"])
        &
        set(new_graph["candidate_ids"])
    )

    candidate_audit_records.append({
        "query_id": query_id,

        "candidate_overlap": overlap,

        "replaced_candidates": 50 - overlap,

        "expanded_failure_peers":
            int((original_graph["labels"] == 0).sum()),

        "revised_failure_peers":
            int((new_graph["labels"] == 0).sum())
    })


revised_candidates_df = pd.DataFrame(
    revised_candidate_records
)

revised_candidate_audit = pd.DataFrame(
    candidate_audit_records
)

assert len(expanded_graphs) == 58
assert len(revised_graphs) == 58
assert len(revised_candidates_df) == 5800

revised_candidates_df.to_csv(
    REVISED_DIR / "revised_candidates.csv",
    index=False
)

revised_candidate_audit.to_csv(
    REVISED_DIR / "candidate_audit.csv",
    index=False
)

display(
    revised_candidate_audit.describe().round(4)
)

print("Expanded candidate graphs:", len(expanded_graphs))
print("Revised candidate graphs:", len(revised_graphs))
print("Total candidate records:", len(revised_candidates_df))

print("\nPASS: Both candidate pools constructed.")


# Original notebook index 292; execution_count=105
assert FITNESS_WEIGHTS == ORIGINAL_FITNESS_WEIGHTS

revised_no_pheromone_config = (
    FROZEN_SEARCH_CONFIG.copy()
)

revised_no_pheromone_config["alpha"] = 0.0

revised_context_records = []
revised_optimization_records = []

for query_index, query_id in enumerate(
    tqdm(REVISED_EVALUATION_IDS)
):

    seed = SEED + query_index

    expanded_graph = expanded_graphs[
        query_id
    ]

    predictive_graph = build_predictive_graph(
        revised_graphs[query_id],
        weight=0.25
    )

    for method in NEW_METHODS:

        start_time = time.perf_counter()

        if method == "Expanded_Top10":

            graph = expanded_graph
            selected = np.arange(CONTEXT_K)

        elif method == "Expanded_Original_ACO":

            graph = expanded_graph

            result = run_development_aco(
                graph,
                ACO_CONFIG,
                seed=seed
            )

            selected = result["selected"]

        elif method == "Tuned_ACO":

            graph = expanded_graph

            result = run_development_aco(
                graph,
                FROZEN_SEARCH_CONFIG,
                seed=seed
            )

            selected = result["selected"]

        elif method == "Revised_Greedy":

            graph = predictive_graph

            result = development_greedy(
                graph
            )

            selected = result["selected"]

        elif method == "Revised_ACO_NoPheromone":

            graph = predictive_graph

            result = run_development_aco(
                graph,
                revised_no_pheromone_config,
                seed=seed
            )

            selected = result["selected"]

        elif method == "Revised_ACO":

            graph = predictive_graph

            result = run_development_aco(
                graph,
                FROZEN_SEARCH_CONFIG,
                seed=seed
            )

            selected = result["selected"]

        else:

            raise ValueError(
                f"Unknown method: {method}"
            )

        runtime = (
            time.perf_counter() - start_time
        )

        assert len(selected) == CONTEXT_K

        assert len(set(selected)) == CONTEXT_K

        # Consistent presentation order:
        # original candidate retrieval rank.

        selected = np.sort(selected)

        components = development_context_components(
            graph,
            selected
        )

        revised_optimization_records.append({

            "query_id": query_id,

            "method": method,

            "seed": seed,

            "fitness":
                development_context_fitness(
                    graph,
                    selected
                ),

            "runtime_seconds": runtime,

            "failure_peers": int(
                (graph["labels"][selected] == 0).sum()
            ),

            **components
        })

        for position, index in enumerate(
            selected,
            start=1
        ):

            revised_context_records.append({

                "query_id": query_id,

                "method": method,

                "context_position": position,

                "evidence_id": f"E{position:02d}",

                "candidate_id":
                    graph["candidate_ids"][index],

                "candidate_label":
                    int(graph["labels"][index]),

                "candidate_rank":
                    int(index + 1),

                "relevance":
                    float(graph["relevance"][index]),

                "quality":
                    float(graph["quality"][index])
            })


revised_selected_contexts = pd.DataFrame(
    revised_context_records
)

revised_optimization_df = pd.DataFrame(
    revised_optimization_records
)

assert len(revised_optimization_df) == 348

assert len(revised_selected_contexts) == 3480

assert not revised_selected_contexts.duplicated([
    "query_id",
    "method",
    "candidate_id"
]).any()

revised_selected_contexts.to_csv(
    REVISED_DIR / "revised_selected_contexts.csv",
    index=False
)

revised_optimization_df.to_csv(
    REVISED_DIR / "revised_optimization_results.csv",
    index=False
)

print("Completed context selections:",
      len(revised_optimization_df))

print("Historical evidence records:",
      len(revised_selected_contexts))

print("\nPASS: Revised historical contexts generated.")


# Original notebook index 293; execution_count=106
historical_metadata_lookup = revised_train.set_index(
    "company_id"
)

evaluation_metadata_lookup = revised_test.set_index(
    "company_id"
)

context_integrity = revised_selected_contexts.copy()

context_integrity["candidate_outcome_date"] = (
    context_integrity["candidate_id"].map(
        historical_metadata_lookup["outcome_date"]
    )
)

context_integrity["query_prediction_date"] = (
    context_integrity["query_id"].map(
        evaluation_metadata_lookup["prediction_date"]
    )
)

assert context_integrity[
    "candidate_outcome_date"
].notna().all()

assert context_integrity[
    "query_prediction_date"
].notna().all()

assert (
    context_integrity["candidate_outcome_date"]
    < context_integrity["query_prediction_date"]
).all()

assert (
    context_integrity["candidate_id"]
    != context_integrity["query_id"]
).all()

assert context_integrity.groupby(
    ["query_id", "method"]
).size().eq(CONTEXT_K).all()

assert context_integrity.groupby(
    "method"
)["query_id"].nunique().eq(58).all()

assert set(
    context_integrity["candidate_id"]
).issubset(
    set(revised_train["company_id"])
)

print("PASS: Historical outcome-date validation.")
print("PASS: No self-retrieval.")
print("PASS: 10 unique peers per context.")
print("PASS: 58 companies per method.")
print("PASS: All evidence belongs to historical population.")


# Original notebook index 294; execution_count=107
revised_context_summary = (
    revised_optimization_df.groupby("method")
    .agg(
        companies=("query_id", "nunique"),

        mean_fitness=("fitness", "mean"),

        mean_relevance=("relevance", "mean"),

        mean_diversity=("diversity", "mean"),

        mean_quality=("quality", "mean"),

        mean_contrastive=("contrastive", "mean"),

        mean_failure_peers=("failure_peers", "mean"),

        mean_runtime=("runtime_seconds", "mean")
    )
    .reset_index()
)

display(
    revised_context_summary.round(6)
)

revised_context_summary.to_csv(
    REVISED_DIR / "revised_context_summary.csv",
    index=False
)

print("\nPASS: Revised context summary generated.")
