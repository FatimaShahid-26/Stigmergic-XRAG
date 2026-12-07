"""Temporal and context integrity checks (event-date only)."""

# Original notebook index 293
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

# Original notebook index 294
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
