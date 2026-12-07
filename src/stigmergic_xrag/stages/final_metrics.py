"""Combine 522 LLM predictions and nine original ML baselines plus expanded LR; calculate metrics and graphs.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 335; execution_count=145
#cell 304

assert len(revised_llm_results) == 348
assert len(reusable_predictions) == 174

new_predictions = revised_llm_results.copy()

new_predictions["inference_source"] = (
    "revised_llm_inference"
)

final_paired_predictions = pd.concat(
    [
        reusable_predictions,
        new_predictions
    ],
    ignore_index=True
)

final_paired_predictions["actual_label"] = (
    final_paired_predictions["query_id"]
    .map(label_lookup)
    .astype(int)
)

assert len(final_paired_predictions) == 522

assert not final_paired_predictions.duplicated(
    ["query_id", "method"]
).any()

assert final_paired_predictions.groupby(
    "query_id"
)["method"].nunique().eq(9).all()

assert final_paired_predictions.groupby(
    "method"
)["query_id"].nunique().eq(58).all()

assert final_paired_predictions["prediction"].isin(
    [0, 1]
).all()

assert final_paired_predictions["model"].eq(
    LLM_MODEL
).all()

assert set(
    final_paired_predictions["method"]
) == set(REVISED_LLM_METHODS)

final_paired_predictions.to_csv(
    REVISED_DIR / "final_paired_predictions.csv",
    index=False
)

print("Total predictions:",
      len(final_paired_predictions))

print("Evaluation companies:",
      final_paired_predictions["query_id"].nunique())

print("Evaluation methods:",
      final_paired_predictions["method"].nunique())

display(
    final_paired_predictions.groupby(
        "method"
    )["query_id"].nunique()
)

print("\nPASS: Complete paired evaluation dataset.")


# Original notebook index 336; execution_count=146
final_metric_records = []

for method, group in (
    final_paired_predictions.groupby("method")
):

    assert len(group) == 58

    assert group["query_id"].is_unique

    metrics = evaluate_predictions(
        group["actual_label"],
        group["prediction"]
    )

    final_metric_records.append({

        "method": method,

        "test_companies": len(group),

        "predicted_success_rate":
            group["prediction"].mean(),

        **metrics
    })

final_llm_metrics = pd.DataFrame(
    final_metric_records
).sort_values(
    "macro_f1",
    ascending=False
).reset_index(drop=True)

display(
    final_llm_metrics[
        [
            "method",
            "test_companies",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "failure_precision",
            "failure_recall",
            "failure_f1",
            "success_recall",
            "mcc",
            "predicted_success_rate"
        ]
    ].round(4)
)

final_llm_metrics.to_csv(
    REVISED_DIR / "final_llm_metrics.csv",
    index=False
)

print("\nPASS: Final LLM metrics calculated.")


# Original notebook index 337; execution_count=147
plot_data = final_llm_metrics.sort_values(
    "macro_f1"
)

colors = [
    "#2563eb"
    if method == "Revised_ACO"
    else "#94a3b8"
    for method in plot_data["method"]
]

plt.figure(figsize=(12, 7))

bars = plt.barh(
    plot_data["method"],
    plot_data["macro_f1"],
    color=colors
)

for bar, value in zip(
    bars,
    plot_data["macro_f1"]
):

    plt.text(
        value + 0.008,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.4f}",
        va="center"
    )

plt.xlabel("Macro-F1")

plt.title(
    "Stigmergic-XRAG: End-to-End LLM Evaluation"
)

plt.xlim(0, 1)

plt.grid(axis="x", alpha=0.25)

plt.tight_layout()

plt.savefig(
    REVISED_DIR / "final_llm_macro_f1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Original notebook index 338; execution_count=148
metric_lookup = final_llm_metrics.set_index(
    "method"
)

comparison_metrics = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "failure_precision",
    "failure_recall",
    "failure_f1",
    "success_recall",
    "mcc"
]

aco_improvement_records = []

for metric in comparison_metrics:

    original = metric_lookup.loc[
        "Original_ACO", metric
    ]

    revised = metric_lookup.loc[
        "Revised_ACO", metric
    ]

    difference = revised - original

    aco_improvement_records.append({

        "metric": metric,

        "original_aco": original,

        "revised_aco": revised,

        "absolute_difference": difference,

        "relative_improvement_pct": (
            difference / original * 100
            if original > 0
            else np.nan
        )
    })

aco_improvement_df = pd.DataFrame(
    aco_improvement_records
)

display(
    aco_improvement_df.round(4)
)

aco_improvement_df.to_csv(
    REVISED_DIR / "original_vs_revised_aco.csv",
    index=False
)

print("\nPASS: Original versus revised ACO compared.")


# Original notebook index 339; execution_count=149
methodological_pairs = [

    (
        "Expanded historical database: Top10",
        "Original_Top10",
        "Expanded_Top10"
    ),

    (
        "Expanded historical database: ACO",
        "Original_ACO",
        "Expanded_Original_ACO"
    ),

    (
        "ACO hyperparameter optimization",
        "Expanded_Original_ACO",
        "Tuned_ACO"
    ),

    (
        "Predictive retrieval and relevance",
        "Tuned_ACO",
        "Revised_ACO"
    ),

    (
        "Pheromone reinforcement",
        "Revised_ACO_NoPheromone",
        "Revised_ACO"
    ),

    (
        "ACO versus Greedy selection",
        "Revised_Greedy",
        "Revised_ACO"
    ),

    (
        "Overall architecture revision",
        "Original_ACO",
        "Revised_ACO"
    ),

    (
        "Revised ACO versus zero-shot",
        "ZeroShot",
        "Revised_ACO"
    ),

    (
        "Revised ACO versus expanded Top10",
        "Expanded_Top10",
        "Revised_ACO"
    )
]

contribution_records = []

for component, baseline, proposed in (
    methodological_pairs
):

    baseline_metrics = metric_lookup.loc[
        baseline
    ]

    proposed_metrics = metric_lookup.loc[
        proposed
    ]

    contribution_records.append({

        "component": component,

        "baseline": baseline,

        "proposed": proposed,

        "baseline_macro_f1":
            baseline_metrics["macro_f1"],

        "proposed_macro_f1":
            proposed_metrics["macro_f1"],

        "macro_f1_difference":
            proposed_metrics["macro_f1"]
            - baseline_metrics["macro_f1"],

        "accuracy_difference":
            proposed_metrics["accuracy"]
            - baseline_metrics["accuracy"],

        "failure_recall_difference":
            proposed_metrics["failure_recall"]
            - baseline_metrics["failure_recall"],

        "balanced_accuracy_difference":
            proposed_metrics["balanced_accuracy"]
            - baseline_metrics["balanced_accuracy"]
    })

methodological_contributions = pd.DataFrame(
    contribution_records
)

display(
    methodological_contributions.round(4)
)

methodological_contributions.to_csv(
    REVISED_DIR / "methodological_contributions.csv",
    index=False
)

print("\nPASS: Methodological contributions evaluated.")


# Original notebook index 340; execution_count=150
plot_data = methodological_contributions.sort_values(
    "macro_f1_difference"
)

colors = [
    "#16a34a" if value >= 0 else "#dc2626"
    for value in plot_data["macro_f1_difference"]
]

plt.figure(figsize=(12, 7))

plt.barh(
    plot_data["component"],
    plot_data["macro_f1_difference"],
    color=colors
)

plt.axvline(
    0,
    color="black",
    linewidth=1
)

plt.xlabel("Change in Macro-F1")

plt.title(
    "Contribution of Methodological Changes"
)

plt.grid(axis="x", alpha=0.25)

plt.tight_layout()

plt.savefig(
    REVISED_DIR / "methodological_contributions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Original notebook index 341; execution_count=153
matched_ml = baseline_predictions_df[
    baseline_predictions_df["company_id"].isin(
        REVISED_EVALUATION_IDS
    )
    &
    baseline_predictions_df["feature_set"]
    .str.lower().eq("original")
    &
    baseline_predictions_df["preprocessing"]
    .eq("P2")
].copy()

assert not matched_ml.empty

matched_ml_records = []

for model_name, group in matched_ml.groupby(
    "model"
):

    assert len(group) == 58

    assert group["company_id"].is_unique

    metrics = evaluate_predictions(
        group["label"],
        group["prediction"]
    )

    matched_ml_records.append({

        "method": model_name,

        "category": "Conventional ML",

        "test_companies": len(group),

        **metrics
    })

matched_ml_metrics = pd.DataFrame(
    matched_ml_records
)

llm_comparison = final_llm_metrics.copy()

llm_comparison["category"] = "LLM"

# Additional ML comparator using the same
# expanded historical database as Revised ACO.

expanded_lr_predictions = (
    revised_feature_model.predict(
        X_revised_test
    )
)

expanded_lr_metrics = evaluate_predictions(
    revised_test["label"].to_numpy(),
    expanded_lr_predictions
)

expanded_ml_df = pd.DataFrame([{

    "method": "Expanded_Weighted_LR",

    "category": "Conventional ML",

    "test_companies": 58,

    **expanded_lr_metrics
}])

final_ml_llm_comparison = pd.concat(
    [
        matched_ml_metrics,
        expanded_ml_df,
        llm_comparison
    ],
    ignore_index=True
).sort_values(
    "macro_f1",
    ascending=False
)

display(
    final_ml_llm_comparison[
        [
            "method",
            "category",
            "test_companies",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "failure_recall",
            "success_recall",
            "mcc"
        ]
    ].round(4)
)

final_ml_llm_comparison.to_csv(
    REVISED_DIR / "final_ml_llm_comparison.csv",
    index=False
)

print("\nPASS: Matched ML and LLM comparison completed.")


# Original notebook index 343; execution_count=154
plot_data = final_ml_llm_comparison.sort_values(
    "macro_f1"
)

colors = []

for row in plot_data.itertuples():

    if row.method == "Revised_ACO":

        colors.append("#2563eb")

    elif row.category == "Conventional ML":

        colors.append("#0d9488")

    else:

        colors.append("#94a3b8")


plt.figure(figsize=(12, 10))

bars = plt.barh(
    plot_data["method"],
    plot_data["macro_f1"],
    color=colors
)

for bar, value in zip(
    bars,
    plot_data["macro_f1"]
):

    plt.text(
        value + 0.008,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.4f}",
        va="center"
    )

plt.xlabel("Macro-F1")

plt.title(
    "Conventional ML versus Explainable LLM Methods"
)

plt.xlim(0, 1)

plt.grid(axis="x", alpha=0.25)

plt.tight_layout()

plt.savefig(
    REVISED_DIR / "final_ml_llm_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
