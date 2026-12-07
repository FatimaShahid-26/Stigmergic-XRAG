"""19-method paired prediction matrix, stratified bootstrap and Holm-adjusted exact McNemar tests.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 344; execution_count=155
#cell 312

statistical_records = []

# LLM predictions
for row in final_paired_predictions.itertuples(index=False):

    statistical_records.append({
        "query_id": row.query_id,
        "method": row.method,
        "actual_label": int(row.actual_label),
        "prediction": int(row.prediction)
    })

# Conventional ML predictions
for row in matched_ml.itertuples(index=False):

    statistical_records.append({
        "query_id": row.company_id,
        "method": row.model,
        "actual_label": int(row.label),
        "prediction": int(row.prediction)
    })

# Expanded weighted Logistic Regression
for query_id, actual, prediction in zip(
    revised_test["company_id"],
    revised_test["label"],
    expanded_lr_predictions
):

    statistical_records.append({
        "query_id": query_id,
        "method": "Expanded_Weighted_LR",
        "actual_label": int(actual),
        "prediction": int(prediction)
    })

statistical_predictions = pd.DataFrame(
    statistical_records
)

assert len(statistical_predictions) == 58 * 19

assert not statistical_predictions.duplicated(
    ["query_id", "method"]
).any()

assert statistical_predictions.groupby(
    "query_id"
)["actual_label"].nunique().eq(1).all()

prediction_matrix = statistical_predictions.pivot(
    index="query_id",
    columns="method",
    values="prediction"
).sort_index()

actual_labels = (
    statistical_predictions
    .drop_duplicates("query_id")
    .set_index("query_id")["actual_label"]
    .reindex(prediction_matrix.index)
    .to_numpy(dtype=int)
)

assert prediction_matrix.shape == (58, 19)
assert not prediction_matrix.isna().any().any()

statistical_predictions.to_csv(
    REVISED_DIR / "unified_statistical_predictions.csv",
    index=False
)

print("Companies:", prediction_matrix.shape[0])
print("Methods:", prediction_matrix.shape[1])
print("Prediction records:", len(statistical_predictions))

print("\nPASS: Unified prediction matrix constructed.")


# Original notebook index 345; execution_count=156
from sklearn.metrics import f1_score
from scipy.stats import binomtest

BOOTSTRAP_ITERATIONS = 5000
BOOTSTRAP_SEED = 42

rng = np.random.default_rng(
    BOOTSTRAP_SEED
)

failure_indices = np.flatnonzero(
    actual_labels == 0
)

success_indices = np.flatnonzero(
    actual_labels == 1
)

bootstrap_indices = np.concatenate(
    [
        rng.choice(
            failure_indices,
            size=(
                BOOTSTRAP_ITERATIONS,
                len(failure_indices)
            ),
            replace=True
        ),

        rng.choice(
            success_indices,
            size=(
                BOOTSTRAP_ITERATIONS,
                len(success_indices)
            ),
            replace=True
        )
    ],
    axis=1
)

bootstrap_actual = actual_labels[
    bootstrap_indices
]


def batch_macro_f1(y_true, y_pred):

    tp = ((y_true == 1) & (y_pred == 1)).sum(axis=1)
    tn = ((y_true == 0) & (y_pred == 0)).sum(axis=1)

    fp = ((y_true == 0) & (y_pred == 1)).sum(axis=1)
    fn = ((y_true == 1) & (y_pred == 0)).sum(axis=1)

    success_f1 = (
        2 * tp / np.maximum(2 * tp + fp + fn, 1)
    )

    failure_f1 = (
        2 * tn / np.maximum(2 * tn + fp + fn, 1)
    )

    return (success_f1 + failure_f1) / 2


bootstrap_scores = {}
confidence_records = []

for method in prediction_matrix.columns:

    predictions = prediction_matrix[
        method
    ].to_numpy(dtype=int)

    observed = f1_score(
        actual_labels,
        predictions,
        average="macro",
        labels=[0, 1],
        zero_division=0
    )

    scores = batch_macro_f1(
        bootstrap_actual,
        predictions[bootstrap_indices]
    )

    bootstrap_scores[method] = scores

    lower, upper = np.percentile(
        scores,
        [2.5, 97.5]
    )

    confidence_records.append({
        "method": method,
        "macro_f1": observed,
        "ci_lower": lower,
        "ci_upper": upper,
        "bootstrap_std": scores.std()
    })

final_confidence_df = pd.DataFrame(
    confidence_records
).sort_values(
    "macro_f1",
    ascending=False
)

display(final_confidence_df.round(4))

final_confidence_df.to_csv(
    REVISED_DIR / "final_bootstrap_confidence_intervals.csv",
    index=False
)

print("\nPASS: Bootstrap confidence intervals calculated.")


# Original notebook index 346; execution_count=157
STATISTICAL_COMPARISONS = [

    ("Revised_ACO", "Original_ACO"),

    ("Revised_ACO", "Expanded_Original_ACO"),

    ("Revised_ACO", "Tuned_ACO"),

    ("Revised_ACO", "Revised_ACO_NoPheromone"),

    ("Revised_ACO", "Revised_Greedy"),

    ("Revised_ACO", "Expanded_Top10"),

    ("Revised_ACO", "Original_Top10"),

    ("Revised_ACO", "ZeroShot"),

    ("Revised_ACO", "Expanded_Weighted_LR"),

    ("Revised_ACO", "B6_WeightedRandomForest"),

    ("Expanded_Original_ACO", "Original_ACO"),

    ("Expanded_Original_ACO", "Expanded_Weighted_LR"),

    ("Expanded_Original_ACO", "Expanded_Top10")
]

observed_lookup = final_confidence_df.set_index(
    "method"
)["macro_f1"]

paired_bootstrap_records = []

for proposed, baseline in STATISTICAL_COMPARISONS:

    differences = (
        bootstrap_scores[proposed]
        - bootstrap_scores[baseline]
    )

    lower, upper = np.percentile(
        differences,
        [2.5, 97.5]
    )

    observed_difference = (
        observed_lookup.loc[proposed]
        - observed_lookup.loc[baseline]
    )

    paired_bootstrap_records.append({

        "proposed": proposed,

        "baseline": baseline,

        "macro_f1_difference":
            observed_difference,

        "ci_lower": lower,

        "ci_upper": upper,

        "ci_excludes_zero": (
            lower > 0 or upper < 0
        ),

        "direction": (
            "Positive"
            if observed_difference > 0
            else "Negative"
            if observed_difference < 0
            else "Equal"
        )
    })

final_paired_bootstrap_df = pd.DataFrame(
    paired_bootstrap_records
)

display(
    final_paired_bootstrap_df.round(4)
)

final_paired_bootstrap_df.to_csv(
    REVISED_DIR / "final_paired_bootstrap.csv",
    index=False
)

print("\nPASS: Paired bootstrap comparisons completed.")


# Original notebook index 347; execution_count=158
from statsmodels.stats.multitest import multipletests

mcnemar_records = []

for proposed, baseline in STATISTICAL_COMPARISONS:

    proposed_correct = (
        prediction_matrix[proposed].to_numpy()
        == actual_labels
    )

    baseline_correct = (
        prediction_matrix[baseline].to_numpy()
        == actual_labels
    )

    both_correct = int(
        (proposed_correct & baseline_correct).sum()
    )

    proposed_only = int(
        (proposed_correct & ~baseline_correct).sum()
    )

    baseline_only = int(
        (~proposed_correct & baseline_correct).sum()
    )

    both_wrong = int(
        (~proposed_correct & ~baseline_correct).sum()
    )

    discordant = proposed_only + baseline_only

    p_value = (
        binomtest(
            proposed_only,
            n=discordant,
            p=0.5,
            alternative="two-sided"
        ).pvalue

        if discordant > 0
        else 1.0
    )

    mcnemar_records.append({

        "proposed": proposed,

        "baseline": baseline,

        "both_correct": both_correct,

        "proposed_only_correct": proposed_only,

        "baseline_only_correct": baseline_only,

        "both_wrong": both_wrong,

        "discordant_pairs": discordant,

        "p_value": p_value
    })

final_mcnemar_df = pd.DataFrame(
    mcnemar_records
)

reject, adjusted_p, _, _ = multipletests(
    final_mcnemar_df["p_value"],
    alpha=0.05,
    method="holm"
)

final_mcnemar_df["adjusted_p_value"] = adjusted_p
final_mcnemar_df["significant"] = reject

display(final_mcnemar_df.round(4))

final_mcnemar_df.to_csv(
    REVISED_DIR / "final_mcnemar_tests.csv",
    index=False
)

print("\nPASS: McNemar tests completed.")


# Original notebook index 348; execution_count=159
plot_data = final_confidence_df.sort_values(
    "macro_f1"
)

lower_errors = (
    plot_data["macro_f1"]
    - plot_data["ci_lower"]
).clip(lower=0)

upper_errors = (
    plot_data["ci_upper"]
    - plot_data["macro_f1"]
).clip(lower=0)

plt.figure(figsize=(11, 10))

plt.errorbar(
    plot_data["macro_f1"],
    plot_data["method"],
    xerr=np.array([
        lower_errors,
        upper_errors
    ]),
    fmt="o",
    capsize=4
)

plt.xlabel("Macro-F1 with 95% bootstrap confidence intervals")

plt.title(
    "Predictive Performance and Statistical Uncertainty"
)

plt.xlim(0, 1)
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig(
    REVISED_DIR / "final_confidence_intervals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
