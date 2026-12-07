"""Original context fitness and prediction diagnostic experiments.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 196; execution_count=7
fitness_prediction_analysis = paired_llm_results[
    paired_llm_results["method"].ne("ZeroShot")
].merge(
    optimization_results,
    on=["query_id", "method"],
    how="left",
    validate="one_to_one"
)

assert len(fitness_prediction_analysis) == 58 * 7

assert fitness_prediction_analysis["fitness"].notna().all()

fitness_prediction_analysis["correct"] = (
    fitness_prediction_analysis["prediction"]
    == fitness_prediction_analysis["actual_label"]
).astype(int)

print(
    "Aligned context and prediction records:",
    len(fitness_prediction_analysis)
)

display(
    fitness_prediction_analysis.groupby("method").agg(
        mean_fitness=("fitness", "mean"),
        accuracy=("correct", "mean"),
        relevance=("relevance", "mean"),
        diversity=("diversity", "mean"),
        quality=("quality", "mean"),
        contrastive=("contrastive", "mean"),
        failed_peers=("failure_peers", "mean")
    ).round(4)
)

fitness_prediction_analysis.to_csv(
    INTERIM_DIR / "fitness_prediction_analysis.csv",
    index=False
)


# Original notebook index 197; execution_count=8
from scipy.stats import spearmanr

objective_columns = [
    "fitness",
    "relevance",
    "diversity",
    "quality",
    "contrastive",
    "failure_peers"
]

correlation_records = []

for method, group in fitness_prediction_analysis.groupby(
    "method"
):

    for objective in objective_columns:

        if (
            group[objective].nunique() < 2
            or group["correct"].nunique() < 2
        ):
            rho = np.nan
            p_value = np.nan

        else:
            rho, p_value = spearmanr(
                group[objective],
                group["correct"]
            )

        correlation_records.append({
            "method": method,
            "objective": objective,
            "spearman_rho": rho,
            "p_value": p_value
        })

objective_correlations = pd.DataFrame(
    correlation_records
)

display(
    objective_correlations.pivot(
        index="method",
        columns="objective",
        values="spearman_rho"
    ).round(4)
)

objective_correlations.to_csv(
    INTERIM_DIR / "objective_prediction_correlations.csv",
    index=False
)


# Original notebook index 198; execution_count=9
context_bias_analysis = (
    fitness_prediction_analysis.groupby("method")
    .agg(
        mean_failure_peers=("failure_peers", "mean"),
        mean_success_peers=("success_peers", "mean"),
        predicted_success_rate=("prediction", "mean"),
        actual_success_rate=("actual_label", "mean"),
        accuracy=("correct", "mean")
    )
)

context_bias_analysis["predicted_failure_rate"] = (
    1 - context_bias_analysis["predicted_success_rate"]
)

context_bias_analysis["context_failure_fraction"] = (
    context_bias_analysis["mean_failure_peers"]
    / CONTEXT_K
)

context_bias_analysis["success_prediction_bias"] = (
    context_bias_analysis["predicted_success_rate"]
    - context_bias_analysis["actual_success_rate"]
)

display(
    context_bias_analysis.round(4)
)

context_bias_analysis.to_csv(
    INTERIM_DIR / "context_prediction_bias.csv"
)


# Original notebook index 199; execution_count=10
missingness_analysis = paired_llm_results.copy()

missingness_lookup = original_df.set_index(
    "company_id"
)[ORIGINAL_FEATURES].isna().sum(axis=1)

missingness_analysis["missing_feature_count"] = (
    missingness_analysis["query_id"].map(
        missingness_lookup
    )
)

missingness_analysis["correct"] = (
    missingness_analysis["prediction"]
    == missingness_analysis["actual_label"]
).astype(int)

missingness_analysis["missingness_group"] = pd.cut(
    missingness_analysis["missing_feature_count"],
    bins=[-1, 0, 2, 8],
    labels=[
        "Complete",
        "1–2 missing",
        "3+ missing"
    ]
)

missingness_summary = (
    missingness_analysis.groupby(
        ["method", "missingness_group"],
        observed=True
    )
    .agg(
        companies=("query_id", "size"),
        accuracy=("correct", "mean"),
        actual_success_rate=("actual_label", "mean"),
        predicted_success_rate=("prediction", "mean")
    )
    .reset_index()
)

display(
    missingness_summary.round(4)
)

missingness_summary.to_csv(
    INTERIM_DIR / "missingness_prediction_analysis.csv",
    index=False
)


# Original notebook index 200; execution_count=15
historical_success_prior = (
    retrieval_train_metadata["label"].mean()
)

historical_failure_prior = (
    1 - historical_success_prior
)

print("Historical success prior:", historical_success_prior)
print("Historical failure prior:", historical_failure_prior)


def predict_from_context(
    group,
    prior_adjusted=False
):

    labels = group["candidate_label"].to_numpy(
        dtype=int
    )

    weights = group["relevance"].to_numpy(
        dtype=float
    )

    success_score = weights[labels == 1].sum()

    failure_score = weights[labels == 0].sum()

    if prior_adjusted:

        success_score /= historical_success_prior

        failure_score /= historical_failure_prior

    total = success_score + failure_score

    probability = (
        success_score / total
        if total > 0
        else 0.5
    )

    return int(probability >= 0.5), probability


print("Context voting classifiers initialized.")


# Original notebook index 201; execution_count=16
context_classifier_predictions = []

for (query_id, method), group in selected_contexts.groupby(
    ["query_id", "method"]
):

    for adjustment in [False, True]:

        prediction, score = predict_from_context(
            group,
            prior_adjusted=adjustment
        )

        context_classifier_predictions.append({

            "query_id": query_id,

            "method": method,

            "classifier": (
                "PriorAdjustedVoting"
                if adjustment
                else "SimilarityWeightedVoting"
            ),

            "actual_label": int(
                label_lookup.loc[query_id]
            ),

            "prediction": prediction,

            "success_score": score
        })

context_classifier_df = pd.DataFrame(
    context_classifier_predictions
)

assert len(context_classifier_df) == 407 * 7 * 2

context_classifier_metrics = []

for (method, classifier), group in (
    context_classifier_df.groupby(
        ["method", "classifier"]
    )
):

    metrics = evaluate_predictions(
        group["actual_label"],
        group["prediction"],
        group["success_score"]
    )

    metrics.update({
        "method": method,
        "classifier": classifier,
        "companies": len(group)
    })

    context_classifier_metrics.append(metrics)

context_classifier_metrics_df = pd.DataFrame(
    context_classifier_metrics
)

display(
    context_classifier_metrics_df[
        [
            "method",
            "classifier",
            "companies",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "failure_recall",
            "success_recall",
            "roc_auc"
        ]
    ].sort_values(
        "macro_f1",
        ascending=False
    ).round(4)
)

context_classifier_df.to_csv(
    INTERIM_DIR / "context_classifier_predictions.csv",
    index=False
)

context_classifier_metrics_df.to_csv(
    INTERIM_DIR / "context_classifier_metrics.csv",
    index=False
)#


# Original notebook index 202; execution_count=17
#cell 187
matched_context_predictions = context_classifier_df[
    context_classifier_df["query_id"].isin(
        complete_query_ids
    )
].copy()

comparison_records = []

for (method, classifier), group in (
    matched_context_predictions.groupby(
        ["method", "classifier"]
    )
):

    assert len(group) == 58

    assert set(group["query_id"]) == set(
        complete_query_ids
    )

    metrics = evaluate_predictions(
        group["actual_label"],
        group["prediction"],
        group["success_score"]
    )

    comparison_records.append({
        "method": method,
        "prediction_mechanism": classifier,
        "companies": len(group),
        **metrics
    })

for method, group in paired_llm_results.groupby(
    "method"
):

    assert len(group) == 58

    metrics = evaluate_predictions(
        group["actual_label"],
        group["prediction"]
    )

    comparison_records.append({
        "method": method,
        "prediction_mechanism": "LLM",
        "companies": len(group),
        **metrics
    })

matched_comparison_df = pd.DataFrame(
    comparison_records
)

display(
    matched_comparison_df[
        [
            "method",
            "prediction_mechanism",
            "companies",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "failure_recall",
            "success_recall",
            "mcc"
        ]
    ].sort_values(
        "macro_f1",
        ascending=False
    ).round(4)
)

matched_comparison_df.to_csv(
    INTERIM_DIR /
    "matched_llm_context_comparison.csv",
    index=False
)

print("\nPASS: Matched comparison completed.")


# Original notebook index 203; execution_count=18
llm_contribution = (
    matched_comparison_df.pivot(
        index="method",
        columns="prediction_mechanism",
        values="macro_f1"
    )
)

llm_contribution["LLM_vs_StandardVoting"] = (
    llm_contribution["LLM"]
    - llm_contribution["SimilarityWeightedVoting"]
)

llm_contribution["LLM_vs_AdjustedVoting"] = (
    llm_contribution["LLM"]
    - llm_contribution["PriorAdjustedVoting"]
)

display(llm_contribution.round(4))

llm_contribution.to_csv(
    INTERIM_DIR / "llm_predictive_contribution.csv"
)
