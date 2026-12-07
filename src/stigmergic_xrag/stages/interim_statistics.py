"""Original 58-company interim metrics, statistical tests, citation screening and blinded review export.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 177; execution_count=205
INTERIM_DIR = LLM_RESULTS_DIR / "interim_evaluation"

INTERIM_DIR.mkdir(
    parents=True,
    exist_ok=True
)

N_INTERIM = len(complete_query_ids)

assert N_INTERIM == 58

assert len(paired_llm_results) == (
    N_INTERIM * len(LLM_METHODS)
)

assert not paired_llm_results.duplicated(
    ["query_id", "method"]
).any()

assert paired_llm_results.groupby(
    "method"
)["query_id"].nunique().eq(N_INTERIM).all()

paired_llm_results.to_csv(
    INTERIM_DIR / "interim_paired_predictions.csv",
    index=False
)

with open(
    INTERIM_DIR / "interim_query_ids.json",
    "w"
) as file:

    json.dump(
        sorted(complete_query_ids),
        file,
        indent=4
    )

print("Interim companies:", N_INTERIM)
print("Paired predictions:", len(paired_llm_results))
print("Methods:", len(LLM_METHODS))

print("\nPASS: Interim evaluation population verified.")


# Original notebook index 178; execution_count=192
interim_metric_records = []

for method, group in paired_llm_results.groupby(
    "method"
):

    assert len(group) == N_INTERIM

    assert set(group["query_id"]) == set(
        complete_query_ids
    )

    metrics = evaluate_predictions(
        y_true=group["actual_label"],
        y_pred=group["prediction"]
    )

    metrics.update({
        "method": method,
        "category": "LLM",
        "test_companies": len(group),
        "mean_latency": group["runtime_seconds"].mean(),
        "mean_input_tokens": group["input_tokens"].mean(),
        "mean_output_tokens": group["output_tokens"].mean()
    })

    interim_metric_records.append(metrics)

interim_llm_metrics = pd.DataFrame(
    interim_metric_records
)

metric_columns = [
    "method",
    "test_companies",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "failure_precision",
    "failure_recall",
    "failure_f1",
    "success_recall",
    "mcc"
]

display(
    interim_llm_metrics[
        metric_columns
    ].sort_values(
        "macro_f1",
        ascending=False
    ).round(4)
)

interim_llm_metrics.to_csv(
    INTERIM_DIR / "interim_llm_metrics.csv",
    index=False
)


# Original notebook index 179; execution_count=193
interim_ml_predictions = baseline_predictions_df[

    baseline_predictions_df["feature_set"].eq(
        "original"
    )

    & baseline_predictions_df["preprocessing"].eq(
        "P2"
    )

    & baseline_predictions_df["company_id"].isin(
        complete_query_ids
    )

].copy()

interim_ml_records = []

for model_name, group in interim_ml_predictions.groupby(
    "model"
):

    assert len(group) == N_INTERIM

    assert set(group["company_id"]) == set(
        complete_query_ids
    )

    metrics = evaluate_predictions(
        y_true=group["label"],
        y_pred=group["prediction"],
        y_probability=group["success_probability"]
    )

    metrics.update({
        "method": model_name,
        "category": "Machine Learning",
        "test_companies": len(group)
    })

    interim_ml_records.append(metrics)

interim_ml_metrics = pd.DataFrame(
    interim_ml_records
)

interim_combined_metrics = pd.concat(
    [
        interim_llm_metrics,
        interim_ml_metrics
    ],
    ignore_index=True
)

display(
    interim_combined_metrics[
        [
            "category",
            "method",
            "test_companies",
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

interim_combined_metrics.to_csv(
    INTERIM_DIR / "interim_ml_llm_comparison.csv",
    index=False
)


# Original notebook index 180; execution_count=194
plot_data = interim_combined_metrics.sort_values(
    "macro_f1",
    ascending=True
)

colors = [

    "#2563eb" if method == "ACO"

    else "#64748b" if category == "Machine Learning"

    else "#14b8a6"

    for method, category in zip(
        plot_data["method"],
        plot_data["category"]
    )
]

plt.figure(figsize=(12, 9))

plt.barh(
    plot_data["method"],
    plot_data["macro_f1"],
    color=colors
)

for i, score in enumerate(plot_data["macro_f1"]):

    plt.text(
        score + 0.01,
        i,
        f"{score:.4f}",
        va="center"
    )

plt.xlabel("Macro-F1")

plt.title(
    f"Interim ML and LLM Comparison — {N_INTERIM} Companies"
)

plt.xlim(0, 1.1)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    INTERIM_DIR / "interim_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Original notebook index 181; execution_count=195
prediction_matrix = paired_llm_results.pivot(
    index="query_id",
    columns="method",
    values="prediction"
)

prediction_matrix = prediction_matrix.reindex(
    sorted(complete_query_ids)
)

assert not prediction_matrix.isna().any().any()

actual_labels = label_lookup.loc[
    prediction_matrix.index
].to_numpy(dtype=int)

for model_name, group in interim_ml_predictions.groupby(
    "model"
):

    model_predictions = group.set_index(
        "company_id"
    )["prediction"]

    prediction_matrix[model_name] = (
        model_predictions.reindex(
            prediction_matrix.index
        )
    )

assert not prediction_matrix.isna().any().any()

print("Prediction matrix:", prediction_matrix.shape)

display(prediction_matrix.head())

print("\nPASS: All model predictions aligned by company.")


# Original notebook index 182; execution_count=196
N_BOOTSTRAP = 5000

bootstrap_rng = np.random.default_rng(SEED)

failure_indices = np.flatnonzero(
    actual_labels == 0
)

success_indices = np.flatnonzero(
    actual_labels == 1
)

bootstrap_indices = np.concatenate(
    [
        bootstrap_rng.choice(
            failure_indices,
            size=(
                N_BOOTSTRAP,
                len(failure_indices)
            ),
            replace=True
        ),

        bootstrap_rng.choice(
            success_indices,
            size=(
                N_BOOTSTRAP,
                len(success_indices)
            ),
            replace=True
        )
    ],
    axis=1
)


def batch_macro_f1(y_true, y_pred):

    tn = (
        (y_true == 0)
        & (y_pred == 0)
    ).sum(axis=1)

    tp = (
        (y_true == 1)
        & (y_pred == 1)
    ).sum(axis=1)

    fp = (
        (y_true == 0)
        & (y_pred == 1)
    ).sum(axis=1)

    fn = (
        (y_true == 1)
        & (y_pred == 0)
    ).sum(axis=1)

    failure_denominator = 2 * tn + fp + fn

    success_denominator = 2 * tp + fp + fn

    failure_f1 = np.divide(
        2 * tn,
        failure_denominator,
        out=np.zeros(len(tn), dtype=float),
        where=failure_denominator != 0
    )

    success_f1 = np.divide(
        2 * tp,
        success_denominator,
        out=np.zeros(len(tp), dtype=float),
        where=success_denominator != 0
    )

    return (failure_f1 + success_f1) / 2


bootstrap_scores = {}

bootstrap_records = []

for method in prediction_matrix.columns:

    predictions = prediction_matrix[
        method
    ].to_numpy(dtype=int)

    scores = batch_macro_f1(
        actual_labels[bootstrap_indices],
        predictions[bootstrap_indices]
    )

    bootstrap_scores[method] = scores

    bootstrap_records.append({
        "method": method,

        "observed_macro_f1": f1_score(
            actual_labels,
            predictions,
            average="macro",
            labels=[0, 1],
            zero_division=0
        ),

        "ci_lower": np.percentile(scores, 2.5),

        "ci_upper": np.percentile(scores, 97.5)
    })

bootstrap_summary = pd.DataFrame(
    bootstrap_records
)

display(
    bootstrap_summary.sort_values(
        "observed_macro_f1",
        ascending=False
    ).round(4)
)

bootstrap_summary.to_csv(
    INTERIM_DIR / "bootstrap_confidence_intervals.csv",
    index=False
)


# Original notebook index 183; execution_count=197
paired_bootstrap_records = []

aco_observed = bootstrap_summary.set_index(
    "method"
).loc[
    "ACO",
    "observed_macro_f1"
]

for method in prediction_matrix.columns:

    if method == "ACO":
        continue

    comparator_observed = bootstrap_summary.set_index(
        "method"
    ).loc[
        method,
        "observed_macro_f1"
    ]

    differences = (
        bootstrap_scores["ACO"]
        - bootstrap_scores[method]
    )

    lower = np.percentile(
        differences, 2.5
    )

    upper = np.percentile(
        differences, 97.5
    )

    paired_bootstrap_records.append({
        "comparison": f"ACO vs {method}",

        "macro_f1_difference":
            aco_observed - comparator_observed,

        "ci_lower": lower,

        "ci_upper": upper,

        "ci_excludes_zero": bool(
            lower > 0 or upper < 0
        )
    })

paired_bootstrap_summary = pd.DataFrame(
    paired_bootstrap_records
)

display(
    paired_bootstrap_summary.round(4)
)

paired_bootstrap_summary.to_csv(
    INTERIM_DIR / "paired_bootstrap_comparison.csv",
    index=False
)


# Original notebook index 184; execution_count=198
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

aco_predictions = prediction_matrix[
    "ACO"
].to_numpy(dtype=int)

aco_correct = (
    aco_predictions == actual_labels
)

mcnemar_records = []

for method in prediction_matrix.columns:

    if method == "ACO":
        continue

    comparator_predictions = prediction_matrix[
        method
    ].to_numpy(dtype=int)

    comparator_correct = (
        comparator_predictions == actual_labels
    )

    aco_only_correct = int(
        (
            aco_correct
            & ~comparator_correct
        ).sum()
    )

    comparator_only_correct = int(
        (
            ~aco_correct
            & comparator_correct
        ).sum()
    )

    discordant = (
        aco_only_correct
        + comparator_only_correct
    )

    if discordant == 0:

        p_value = 1.0

    else:

        p_value = binomtest(
            aco_only_correct,
            discordant,
            p=0.5,
            alternative="two-sided"
        ).pvalue

    mcnemar_records.append({
        "comparison": f"ACO vs {method}",

        "aco_only_correct": aco_only_correct,

        "comparator_only_correct":
            comparator_only_correct,

        "discordant_predictions": discordant,

        "p_value": p_value
    })

mcnemar_results = pd.DataFrame(
    mcnemar_records
)

reject, adjusted_p, _, _ = multipletests(
    mcnemar_results["p_value"],
    alpha=0.05,
    method="holm"
)

mcnemar_results["adjusted_p_value"] = adjusted_p

mcnemar_results["significant"] = reject

display(
    mcnemar_results.round(4)
)

mcnemar_results.to_csv(
    INTERIM_DIR / "mcnemar_tests.csv",
    index=False
)


# Original notebook index 185; execution_count=199
ci_plot = bootstrap_summary.sort_values(
    "observed_macro_f1",
    ascending=True
).reset_index(drop=True)

plt.figure(figsize=(12, 9))

for i, row in ci_plot.iterrows():

    color = (
        "#2563eb"
        if row["method"] == "ACO"
        else "#64748b"
    )

    plt.hlines(
        y=i,
        xmin=row["ci_lower"],
        xmax=row["ci_upper"],
        color=color,
        linewidth=2
    )

    plt.scatter(
        row["observed_macro_f1"],
        i,
        color=color,
        s=45
    )

plt.yticks(
    range(len(ci_plot)),
    ci_plot["method"]
)

plt.xlabel("Macro-F1 with 95% Bootstrap Interval")

plt.title(
    f"Interim Model Performance Uncertainty — {N_INTERIM} Companies"
)

plt.xlim(0, 1)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    INTERIM_DIR / "bootstrap_confidence_intervals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Original notebook index 186; execution_count=200
import re

interim_citation_records = []

for row in paired_llm_results.itertuples(index=False):

    mentioned_ids = set(
        re.findall(
            r"\bE\d+\b",
            row.explanation
        )
    )

    returned_ids = {
        value
        for value in row.cited_evidence
        if isinstance(value, str)
    }

    allowed_ids = {

        peer["evidence_id"]

        for peer in context_lookup.get(
            (row.query_id, row.method),
            []
        )
    }

    invalid_ids = (
        mentioned_ids | returned_ids
    ) - allowed_ids

    interim_citation_records.append({
        "query_id": row.query_id,

        "method": row.method,

        "valid_citations":
            len(invalid_ids) == 0,

        "citation_consistency":
            mentioned_ids == returned_ids,

        "uses_evidence":
            bool(mentioned_ids or returned_ids),

        "number_of_cited_peers":
            len(returned_ids),

        "missing_citations":
            len(mentioned_ids - returned_ids),

        "extra_citations":
            len(returned_ids - mentioned_ids),

        "explanation_words":
            len(row.explanation.split())
    })

interim_citation_audit = pd.DataFrame(
    interim_citation_records
)

interim_citation_summary = (
    interim_citation_audit.groupby("method")
    .agg(
        valid_citations=(
            "valid_citations", "mean"
        ),

        citation_consistency=(
            "citation_consistency", "mean"
        ),

        evidence_usage=(
            "uses_evidence", "mean"
        ),

        mean_cited_peers=(
            "number_of_cited_peers", "mean"
        ),

        mean_explanation_words=(
            "explanation_words", "mean"
        )
    )
)

display(
    interim_citation_summary.round(4)
)

interim_citation_audit.to_csv(
    INTERIM_DIR / "citation_audit.csv",
    index=False
)

interim_citation_summary.to_csv(
    INTERIM_DIR / "citation_summary.csv"
)


# Original notebook index 187; execution_count=201
missing_funding_patterns = [
    r"\bzero (?:documented |disclosed |recorded )?funding\b",

    r"\bno funding\b",

    r"\bno capital\b",

    r"\bhas not raised\b",

    r"\bwithout funding\b",

    r"\black of (?:documented |financial )?funding\b",

    r"\babsence of funding\b"
]

missing_age_patterns = [
    r"\bzero company age\b",

    r"\bnewly founded\b",

    r"\bvery young company\b",

    r"\bstartup is young\b"
]

screening_records = []

for row in paired_llm_results.itertuples(index=False):

    target = raw_feature_lookup.loc[
        row.query_id
    ]

    explanation = row.explanation.lower()

    funding_missing = pd.isna(
        target["total_funding"]
    )

    age_missing = pd.isna(
        target["company_age"]
    )

    funding_matches = [

        pattern

        for pattern in missing_funding_patterns

        if re.search(pattern, explanation)
    ]

    age_matches = [

        pattern

        for pattern in missing_age_patterns

        if re.search(pattern, explanation)
    ]

    screening_records.append({
        "query_id": row.query_id,

        "method": row.method,

        "funding_missing": bool(funding_missing),

        "age_missing": bool(age_missing),

        "potential_funding_error": bool(
            funding_missing and funding_matches
        ),

        "potential_age_error": bool(
            age_missing and age_matches
        ),

        "explanation": row.explanation,

        "limitations": row.limitations
    })

missing_data_screen = pd.DataFrame(
    screening_records
)

missing_data_screen["requires_review"] = (

    missing_data_screen["potential_funding_error"]

    | missing_data_screen["potential_age_error"]
)

display(

    missing_data_screen.groupby("method").agg(

        missing_funding_queries=(
            "funding_missing", "sum"
        ),

        potential_funding_errors=(
            "potential_funding_error", "sum"
        ),

        potential_age_errors=(
            "potential_age_error", "sum"
        ),

        flagged_explanations=(
            "requires_review", "sum"
        )
    )
)

missing_data_screen.to_csv(
    INTERIM_DIR / "missing_data_screen.csv",
    index=False
)

display(

    missing_data_screen[
        missing_data_screen["requires_review"]
    ][
        [
            "query_id",
            "method",
            "explanation"
        ]
    ].head(10)
)


# Original notebook index 188; execution_count=2
review_rng = np.random.default_rng(SEED)

REVIEW_SAMPLE_SIZE = 20

review_query_ids = sorted(

    review_rng.choice(

        sorted(complete_query_ids),

        size=REVIEW_SAMPLE_SIZE,

        replace=False

    ).tolist()
)

review_source = paired_llm_results[

    paired_llm_results["query_id"].isin(
        review_query_ids
    )
].copy()

review_source = review_source.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

review_records = []

review_mapping = []

for index, row in review_source.iterrows():

    review_id = f"R{index + 1:04d}"

    messages = build_messages(
        row["query_id"],
        row["method"]
    )

    payload = json.loads(
        messages[1]["content"]
    )

    review_records.append({
        "review_id": review_id,

        "target_features": json.dumps(
            payload["target_startup"]
        ),

        "historical_evidence": json.dumps(
            payload["historical_peers"]
        ),

        "predicted_outcome":
            row["prediction_text"],

        "explanation":
            row["explanation"],

        "cited_evidence": json.dumps(
            row["cited_evidence"]
        ),

        "limitations":
            row["limitations"],

        "supported_claims": "",

        "unsupported_claims": "",

        "correctly_attributed_claims": "",

        "total_citation_claims": "",

        "missing_data_handled_correctly": "",

        "comparative_reasoning_correct": "",

        "uncertainty_acknowledged": "",

        "reviewer_notes": ""
    })

    review_mapping.append({
        "review_id": review_id,

        "query_id": row["query_id"],

        "method": row["method"]
    })

review_dataset = pd.DataFrame(
    review_records
)

review_mapping_df = pd.DataFrame(
    review_mapping
)

review_dataset.to_csv(
    INTERIM_DIR / "blinded_explanation_review.csv",
    index=False
)

review_mapping_df.to_csv(
    INTERIM_DIR / "private_review_mapping.csv",
    index=False
)

print("Companies sampled:", REVIEW_SAMPLE_SIZE)

print(
    "Explanations for review:",
    len(review_dataset)
)

print("Blinded review dataset generated.")
