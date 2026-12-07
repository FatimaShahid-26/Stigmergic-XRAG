from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests


COMPARISON_PAIRS = [

    ("Original_ACO", "Original_Top10"),

    ("Expanded_Original_ACO", "Expanded_Top10"),

    ("Revised_ACO", "Expanded_Top10"),

    ("Revised_ACO", "Original_ACO"),

    ("Revised_ACO", "Revised_Greedy"),

    ("Revised_ACO", "Revised_ACO_NoPheromone"),

    ("Tuned_ACO", "Expanded_Original_ACO"),

    ("Revised_ACO", "Tuned_ACO"),

]


BINARY_METRICS = [

    "citation_consistency",

    "uses_evidence",

]


CONTINUOUS_METRICS = [

    "evidence_utilization",

    "declared_citations",

    "explanation_words",

    "limitations_words",

]


BOOTSTRAP_ITERATIONS = 5000
RANDOM_SEED = 42


# ============================================================
# 1. Prepare paired explanation data
# ============================================================

def prepare_paired_data(
    audit,
    proposed,
    baseline
):

    proposed_df = audit[
        audit["method"] == proposed
    ].set_index("query_id").sort_index()

    baseline_df = audit[
        audit["method"] == baseline
    ].set_index("query_id").sort_index()

    assert proposed_df.index.is_unique
    assert baseline_df.index.is_unique

    assert proposed_df.index.equals(
        baseline_df.index
    )

    assert len(proposed_df) == 58

    assert np.array_equal(
        proposed_df["actual_label"],
        baseline_df["actual_label"]
    )

    return proposed_df, baseline_df


# ============================================================
# 2. Shared stratified bootstrap indices
# ============================================================

def build_bootstrap_indices(
    labels,
    iterations=BOOTSTRAP_ITERATIONS,
    seed=RANDOM_SEED
):

    rng = np.random.default_rng(seed)

    sampled_groups = []

    for label in sorted(np.unique(labels)):

        indices = np.flatnonzero(
            labels == label
        )

        sampled_groups.append(

            rng.choice(
                indices,
                size=(iterations, len(indices)),
                replace=True
            )

        )

    return np.concatenate(
        sampled_groups,
        axis=1
    )


# ============================================================
# 3. Exact paired McNemar test
# ============================================================

def paired_binary_test(
    proposed_values,
    baseline_values
):

    proposed_values = np.asarray(
        proposed_values,
        dtype=bool
    )

    baseline_values = np.asarray(
        baseline_values,
        dtype=bool
    )

    proposed_only = int(
        (
            proposed_values
            & ~baseline_values
        ).sum()
    )

    baseline_only = int(
        (
            ~proposed_values
            & baseline_values
        ).sum()
    )

    discordant = (
        proposed_only + baseline_only
    )

    p_value = (

        binomtest(
            proposed_only,
            n=discordant,
            p=0.5,
            alternative="two-sided"
        ).pvalue

        if discordant
        else 1.0

    )

    return {

        "proposed_rate":
            float(proposed_values.mean()),

        "baseline_rate":
            float(baseline_values.mean()),

        "absolute_difference": float(

            proposed_values.mean()
            - baseline_values.mean()

        ),

        "proposed_only": proposed_only,

        "baseline_only": baseline_only,

        "discordant_pairs": discordant,

        "p_value": float(p_value),

    }


# ============================================================
# 4. Paired bootstrap confidence interval
# ============================================================

def paired_bootstrap(
    proposed_values,
    baseline_values,
    bootstrap_indices
):

    proposed_values = np.asarray(
        proposed_values,
        dtype=float
    )

    baseline_values = np.asarray(
        baseline_values,
        dtype=float
    )

    assert np.isfinite(
        proposed_values
    ).all()

    assert np.isfinite(
        baseline_values
    ).all()

    differences = (

        proposed_values
        - baseline_values

    )

    bootstrap_differences = (

        differences[
            bootstrap_indices
        ].mean(axis=1)

    )

    lower, upper = np.percentile(
        bootstrap_differences,
        [2.5, 97.5]
    )

    return {

        "proposed_mean":
            float(proposed_values.mean()),

        "baseline_mean":
            float(baseline_values.mean()),

        "absolute_difference":
            float(differences.mean()),

        "ci_lower":
            float(lower),

        "ci_upper":
            float(upper),

        "ci_excludes_zero": bool(

            lower > 0 or upper < 0

        ),

    }


# ============================================================
# 5. Run paired explanation statistics
# ============================================================

def run_explanation_statistics(
    reproduction_dir
):

    evaluation_dir = (

        Path(reproduction_dir)
        / "results"
        / "revised_evaluation"
        / "explanation_evaluation"

    )

    audit = pd.read_csv(

        evaluation_dir
        / "explanation_citation_audit.csv"

    )

    assert len(audit) == 522

    binary_records = []
    bootstrap_records = []

    for proposed, baseline in COMPARISON_PAIRS:

        proposed_df, baseline_df = (
            prepare_paired_data(
                audit,
                proposed,
                baseline
            )
        )

        labels = proposed_df[
            "actual_label"
        ].to_numpy()

        bootstrap_indices = (
            build_bootstrap_indices(labels)
        )

        # Binary metrics

        for metric in BINARY_METRICS:

            result = paired_binary_test(

                proposed_df[metric],

                baseline_df[metric]

            )

            interval = paired_bootstrap(

                proposed_df[metric],

                baseline_df[metric],

                bootstrap_indices

            )

            binary_records.append({

                "proposed": proposed,

                "baseline": baseline,

                "metric": metric,

                "companies": len(proposed_df),

                **result,

                "ci_lower":
                    interval["ci_lower"],

                "ci_upper":
                    interval["ci_upper"],

            })

        # Continuous/count metrics

        for metric in CONTINUOUS_METRICS:

            result = paired_bootstrap(

                proposed_df[metric],

                baseline_df[metric],

                bootstrap_indices

            )

            bootstrap_records.append({

                "proposed": proposed,

                "baseline": baseline,

                "metric": metric,

                "companies": len(proposed_df),

                **result,

            })

    binary_results = pd.DataFrame(
        binary_records
    )

    bootstrap_results = pd.DataFrame(
        bootstrap_records
    )

    # Adjust across all binary-metric comparisons

    reject, adjusted, _, _ = multipletests(

        binary_results["p_value"],

        alpha=0.05,

        method="holm"

    )

    binary_results[
        "adjusted_p_value"
    ] = adjusted

    binary_results[
        "significant"
    ] = reject

    binary_results.to_csv(

        evaluation_dir
        / "paired_explanation_binary_tests.csv",

        index=False

    )

    bootstrap_results.to_csv(

        evaluation_dir
        / "paired_explanation_bootstrap.csv",

        index=False

    )

    print("\nPAIRED EXPLANATION BINARY TESTS")
    print("=" * 80)

    print(

        binary_results.round(4).to_string(
            index=False
        )

    )

    print("\nPAIRED EXPLANATION BOOTSTRAP")
    print("=" * 80)

    print(

        bootstrap_results.round(4).to_string(
            index=False
        )

    )

    print("\nSUMMARY")
    print("=" * 80)

    print(

        "Binary comparisons:",
        len(binary_results)

    )

    print(

        "Significant after Holm correction:",
        int(binary_results["significant"].sum())

    )

    print(

        "Bootstrap comparisons:",
        len(bootstrap_results)

    )

    print(

        "Unadjusted intervals excluding zero:",
        int(
            bootstrap_results[
                "ci_excludes_zero"
            ].sum()
        )

    )

    print(
        "\nPASS: Paired explanation "
        "statistics completed."
    )

    return binary_results, bootstrap_results