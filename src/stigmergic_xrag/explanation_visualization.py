from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


METHOD_LABELS = {
    "Original_ACO": "Original ACO",
    "Original_Top10": "Original Top-10",
    "Expanded_Original_ACO": "Expanded Original ACO",
    "Expanded_Top10": "Expanded Top-10",
    "Tuned_ACO": "Tuned ACO",
    "Revised_ACO": "Revised ACO",
    "Revised_ACO_NoPheromone": "ACO Without Pheromones",
    "Revised_Greedy": "Revised Greedy",
    "ZeroShot": "Zero-Shot",
}


def method_color(method):

    if method == "Revised_ACO":
        return "#1565C0"

    if "ACO" in method:
        return "#64B5F6"

    return "#9E9E9E"


def save_figure(fig, output_path):

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path.name)


# ============================================================
# 1. Horizontal comparison chart
# ============================================================

def plot_metric(
    summary,
    metric,
    title,
    xlabel,
    output_path
):

    data = (
        summary[
            summary["method"] != "ZeroShot"
        ]
        .sort_values(metric)
        .copy()
    )

    values = data[metric] * 100

    labels = data["method"].map(
        METHOD_LABELS
    )

    colors = [
        method_color(method)
        for method in data["method"]
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.barh(
        labels,
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)

    ax.set_xlim(0, 110)

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    save_figure(
        fig,
        output_path
    )


# ============================================================
# 2. Prediction versus explanation characteristics
# ============================================================

def plot_prediction_explanation_tradeoff(
    summary,
    predictive_metrics,
    output_path
):

    data = summary.merge(
        predictive_metrics[[
            "method",
            "macro_f1"
        ]],
        on="method",
        validate="one_to_one"
    )

    data = data[
        data["method"] != "ZeroShot"
    ]

    assert len(data) == 8

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    for row in data.itertuples(
        index=False
    ):

        ax.scatter(
            row.macro_f1,
            row.citation_consistency_rate * 100,
            s=90,
            color=method_color(row.method),
            edgecolor="black",
            linewidth=0.5
        )

        ax.annotate(
            METHOD_LABELS[row.method],
            (
                row.macro_f1,
                row.citation_consistency_rate * 100
            ),
            xytext=(6, 7),
            textcoords="offset points",
            fontsize=9
        )

    ax.set_xlabel(
        "Predictive Macro-F1"
    )

    ax.set_ylabel(
        "Citation Consistency (%)"
    )

    ax.set_title(
        "Predictive Performance versus "
        "Citation Consistency"
    )

    ax.set_xlim(0.44, 0.59)
    ax.set_ylim(75, 98)

    ax.grid(alpha=0.2)

    save_figure(
        fig,
        output_path
    )


# ============================================================
# 3. Paired citation consistency confidence intervals
# ============================================================

def plot_paired_citation_differences(
    binary_results,
    output_path
):

    data = binary_results[
        binary_results["metric"]
        == "citation_consistency"
    ].copy()

    data = data.sort_values(
        "absolute_difference"
    )

    labels = [

        METHOD_LABELS[row.proposed]
        + " vs. "
        + METHOD_LABELS[row.baseline]

        for row in data.itertuples(
            index=False
        )

    ]

    differences = (
        data["absolute_difference"].to_numpy()
        * 100
    )

    lower = (
        data["ci_lower"].to_numpy()
        * 100
    )

    upper = (
        data["ci_upper"].to_numpy()
        * 100
    )

    errors = np.vstack([

        np.maximum(differences - lower, 0),

        np.maximum(upper - differences, 0)

    ])

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    ax.errorbar(
        differences,
        labels,
        xerr=errors,
        fmt="o",
        color="#1565C0",
        capsize=4
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    ax.set_xlabel(
        "Citation Consistency Difference "
        "(Percentage Points)"
    )

    ax.set_title(
        "Paired Citation Consistency Differences\n"
        "95% Unadjusted Bootstrap Confidence Intervals"
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    save_figure(
        fig,
        output_path
    )


# ============================================================
# 4. Main visualization pipeline
# ============================================================

def run_explanation_visualizations(
    reproduction_dir
):

    results_dir = (

        Path(reproduction_dir)
        / "results"
        / "revised_evaluation"

    )

    evaluation_dir = (
        results_dir
        / "explanation_evaluation"
    )

    summary = pd.read_csv(
        evaluation_dir
        / "explanation_citation_summary.csv"
    )

    predictive_metrics = pd.read_csv(
        results_dir
        / "final_llm_metrics.csv"
    )

    binary_results = pd.read_csv(
        evaluation_dir
        / "paired_explanation_binary_tests.csv"
    )

    assert len(summary) == 9
    assert len(binary_results) == 16

    plot_metric(

        summary,

        "citation_consistency_rate",

        "Citation Consistency Across RAG Methods",

        "Citation Consistency (%)",

        evaluation_dir
        / "citation_consistency_comparison.png"

    )

    plot_metric(

        summary,

        "mean_evidence_utilization",

        "Historical Evidence Utilization",

        "Referenced Historical Evidence (%)",

        evaluation_dir
        / "evidence_utilization_comparison.png"

    )

    plot_prediction_explanation_tradeoff(

        summary,

        predictive_metrics,

        evaluation_dir
        / "prediction_explanation_tradeoff.png"

    )

    plot_paired_citation_differences(

        binary_results,

        evaluation_dir
        / "paired_citation_consistency_intervals.png"

    )

    print(
        "\nPASS: Explanation visualizations generated."
    )