import ast
import json
import re

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_METHODS = {
    "ZeroShot",
    "Original_Top10",
    "Original_ACO",
    "Expanded_Top10",
    "Expanded_Original_ACO",
    "Tuned_ACO",
    "Revised_Greedy",
    "Revised_ACO_NoPheromone",
    "Revised_ACO",
}

ORIGINAL_METHOD_MAPPING = {
    "Original_Top10": "Top10",
    "Original_ACO": "ACO",
}

EVIDENCE_PATTERN = re.compile(
    r"\bE\d+\b",
    flags=re.IGNORECASE
)


# ============================================================
# 1. Citation normalization
# ============================================================

def normalize_citations(value):

    if isinstance(value, str):

        try:
            value = json.loads(value)

        except (ValueError, TypeError):
            value = ast.literal_eval(value)

    if isinstance(value, np.ndarray):
        value = value.tolist()

    if not isinstance(value, list):
        raise ValueError(
            f"Invalid citation representation: {type(value)}"
        )

    if not all(
        isinstance(item, str)
        for item in value
    ):
        raise ValueError(
            "All citation IDs must be strings."
        )

    return [
        item.strip().upper()
        for item in value
    ]


def extract_mentioned_citations(text):

    return {
        match.upper()
        for match in EVIDENCE_PATTERN.findall(
            str(text)
        )
    }


# ============================================================
# 2. Load research artifacts
# ============================================================

def load_explanation_inputs(
    source_dir,
    reproduction_dir
):

    source_dir = Path(source_dir)

    results_dir = (
        Path(reproduction_dir)
        / "results"
        / "revised_evaluation"
    )

    predictions = pd.read_csv(
        results_dir
        / "final_paired_predictions.csv"
    )

    original_contexts = pd.read_csv(
        source_dir
        / "results"
        / "optimization"
        / "selected_contexts.csv"
    )

    revised_contexts = pd.read_csv(
        results_dir
        / "revised_selected_contexts.csv"
    )

    identical_prompts = pd.read_csv(
        results_dir
        / "identical_prompt_variability.csv"
    )

    with (
        results_dir
        / "revised_request_manifest.jsonl"
    ).open(
        "r",
        encoding="utf-8"
    ) as file:

        manifest = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    validate_prediction_structure(predictions)

    return {
        "predictions": predictions,
        "original_contexts": original_contexts,
        "revised_contexts": revised_contexts,
        "identical_prompts": identical_prompts,
        "manifest": manifest,
    }


# ============================================================
# 3. Validate prediction structure
# ============================================================

def validate_prediction_structure(predictions):

    required = {
        "query_id",
        "method",
        "prediction",
        "actual_label",
        "explanation",
        "cited_evidence",
        "limitations",
    }

    assert required.issubset(
        predictions.columns
    )

    assert len(predictions) == 522

    assert predictions[
        "query_id"
    ].nunique() == 58

    assert set(
        predictions["method"]
    ) == EXPECTED_METHODS

    assert not predictions.duplicated(
        ["query_id", "method"]
    ).any()

    assert predictions.groupby(
        "method"
    ).size().eq(58).all()

    assert predictions.groupby(
        "query_id"
    ).size().eq(9).all()

    assert predictions.groupby(
        "query_id"
    )["actual_label"].nunique().eq(1).all()

    assert predictions[
        list(required)
    ].notna().all().all()

    assert predictions["prediction"].isin(
        [0, 1]
    ).all()

    assert predictions["actual_label"].isin(
        [0, 1]
    ).all()


# ============================================================
# 4. Reconstruct available evidence
# ============================================================

def build_evidence_lookup(
    original_contexts,
    revised_contexts,
    manifest
):

    lookup = {}

    # Original retrieval contexts
    for (query_id, method), group in (
        original_contexts.groupby(
            ["query_id", "method"]
        )
    ):

        if method not in {"ACO", "Top10"}:
            continue

        group = group.sort_values(
            "context_position"
        )

        assert len(group) == 10

        assert group[
            "candidate_id"
        ].nunique() == 10

        lookup[(query_id, method)] = {

            f"E{i:02d}"

            for i in range(1, len(group) + 1)

        }

    # Revised contexts
    revised_lookup = {}

    for (query_id, method), group in (
        revised_contexts.groupby(
            ["query_id", "method"]
        )
    ):

        assert len(group) == 10

        assert group[
            "candidate_id"
        ].nunique() == 10

        evidence_ids = set(
            group["evidence_id"].astype(str)
        )

        assert len(evidence_ids) == 10

        revised_lookup[
            (query_id, method)
        ] = evidence_ids

    # Verify against actual prompt manifest
    assert len(manifest) == 348

    verified_keys = set()

    for record in manifest:

        key = (
            record["query_id"],
            record["method"]
        )

        assert key not in verified_keys

        payload = json.loads(
            record["messages"][1]["content"]
        )

        prompt_ids = {

            peer["evidence_id"]

            for peer in payload[
                "historical_peers"
            ]

        }

        assert len(prompt_ids) == 10

        assert prompt_ids == revised_lookup[key], (
            f"Context and prompt mismatch: {key}"
        )

        lookup[key] = prompt_ids

        verified_keys.add(key)

    assert verified_keys == set(
        revised_lookup
    )

    return lookup


# ============================================================
# 5. Evaluate individual explanations
# ============================================================

def evaluate_explanations(
    predictions,
    evidence_lookup
):

    records = []

    for row in predictions.itertuples(
        index=False
    ):

        source_method = (
            ORIGINAL_METHOD_MAPPING.get(
                row.method,
                row.method
            )
        )

        if row.method == "ZeroShot":

            available_ids = set()

        else:

            available_ids = evidence_lookup[
                (row.query_id, source_method)
            ]

        citation_list = normalize_citations(
            row.cited_evidence
        )

        declared_ids = set(citation_list)

        mentioned_ids = (
            extract_mentioned_citations(
                row.explanation
            )
        )

        limitation_ids = (
            extract_mentioned_citations(
                row.limitations
            )
        )

        referenced_ids = (
            declared_ids
            | mentioned_ids
            | limitation_ids
        )

        invalid_ids = (
            referenced_ids - available_ids
        )

        cited_valid_ids = (
            referenced_ids & available_ids
        )

        evidence_count = len(
            available_ids
        )

        records.append({

            "query_id": row.query_id,

            "method": row.method,

            "actual_label": int(
                row.actual_label
            ),

            "prediction": int(
                row.prediction
            ),

            "prediction_correct": (
                row.prediction
                == row.actual_label
            ),

            "available_evidence":
                evidence_count,

            "declared_citations":
                len(declared_ids),

            "mentioned_citations":
                len(mentioned_ids),

            "duplicate_declared_citations": (
                len(citation_list)
                - len(declared_ids)
            ),

            "valid_citations": (
                len(invalid_ids) == 0
            ),

            "invalid_citation_count":
                len(invalid_ids),

            "invalid_citation_ids":
                json.dumps(
                    sorted(invalid_ids)
                ),

            "citation_consistency": (
                declared_ids == mentioned_ids
            ),

            "uses_evidence": (
                len(
                    mentioned_ids
                    & available_ids
                ) > 0
            ),

            "declares_evidence": (
                len(declared_ids) > 0
            ),

            "citation_precision": (
                len(cited_valid_ids)
                / len(referenced_ids)

                if referenced_ids
                else np.nan
            ),

            "evidence_utilization": (
                len(cited_valid_ids)
                / evidence_count

                if evidence_count
                else np.nan
            ),

            "explanation_words": len(
                str(row.explanation).split()
            ),

            "limitations_words": len(
                str(row.limitations).split()
            ),

            "limitations_disclosed": (
                bool(
                    str(row.limitations).strip()
                )
            ),

            "declared_ids": json.dumps(
                sorted(declared_ids)
            ),

            "mentioned_ids": json.dumps(
                sorted(mentioned_ids)
            ),
        })

    audit = pd.DataFrame(records)

    assert len(audit) == len(predictions)

    return audit


# ============================================================
# 6. Aggregate explanation metrics
# ============================================================

def summarize_explanations(audit):

    return (

        audit.groupby("method")

        .agg(

            explanations=(
                "query_id", "size"
            ),

            valid_citation_rate=(
                "valid_citations", "mean"
            ),

            citation_consistency_rate=(
                "citation_consistency", "mean"
            ),

            evidence_use_rate=(
                "uses_evidence", "mean"
            ),

            declared_evidence_rate=(
                "declares_evidence", "mean"
            ),

            mean_citation_precision=(
                "citation_precision", "mean"
            ),

            mean_citations=(
                "declared_citations", "mean"
            ),

            mean_evidence_utilization=(
                "evidence_utilization", "mean"
            ),

            mean_explanation_words=(
                "explanation_words", "mean"
            ),

            mean_limitations_words=(
                "limitations_words", "mean"
            ),

            limitations_disclosure_rate=(
                "limitations_disclosed", "mean"
            ),

            invalid_citations=(
                "invalid_citation_count", "sum"
            ),

            duplicate_citations=(
                "duplicate_declared_citations",
                "sum"
            ),

        )

        .reset_index()
    )


# ============================================================
# 7. Explanation characteristics versus correctness
# ============================================================

def summarize_by_correctness(audit):

    rag_audit = audit[
        audit["method"] != "ZeroShot"
    ]

    return (

        rag_audit.groupby(
            ["method", "prediction_correct"]
        )

        .agg(

            explanations=(
                "query_id", "size"
            ),

            citation_validity=(
                "valid_citations", "mean"
            ),

            citation_consistency=(
                "citation_consistency", "mean"
            ),

            evidence_use_rate=(
                "uses_evidence", "mean"
            ),

            mean_citations=(
                "declared_citations", "mean"
            ),

            mean_evidence_utilization=(
                "evidence_utilization", "mean"
            ),

            mean_explanation_words=(
                "explanation_words", "mean"
            ),

        )

        .reset_index()
    )


# ============================================================
# 8. Identical-prompt explanation variability
# ============================================================

def evaluate_identical_prompts(
    predictions,
    identical_prompts
):

    lookup = predictions.set_index(
        ["query_id", "method"]
    )

    records = []

    for row in identical_prompts.itertuples(
        index=False
    ):

        response_a = lookup.loc[
            (row.query_id, row.method_a)
        ]

        response_b = lookup.loc[
            (row.query_id, row.method_b)
        ]

        citations_a = set(
            normalize_citations(
                response_a["cited_evidence"]
            )
        )

        citations_b = set(
            normalize_citations(
                response_b["cited_evidence"]
            )
        )

        union = citations_a | citations_b

        intersection = (
            citations_a & citations_b
        )

        citation_jaccard = (

            len(intersection) / len(union)

            if union else 1.0

        )

        records.append({

            "query_id": row.query_id,

            "method_a": row.method_a,

            "method_b": row.method_b,

            "prediction_agreement": (
                response_a["prediction"]
                == response_b["prediction"]
            ),

            "exact_explanation_match": (
                response_a["explanation"]
                == response_b["explanation"]
            ),

            "exact_limitations_match": (
                response_a["limitations"]
                == response_b["limitations"]
            ),

            "citation_set_match": (
                citations_a == citations_b
            ),

            "citation_jaccard":
                citation_jaccard,

            "explanation_a":
                response_a["explanation"],

            "explanation_b":
                response_b["explanation"],

        })

    result = pd.DataFrame(records)

    assert len(result) == 18

    return result


# ============================================================
# 9. Main explanation evaluation pipeline
# ============================================================

def run_explanation_evaluation(
    source_dir,
    reproduction_dir
):

    output_dir = (
        Path(reproduction_dir)
        / "results"
        / "revised_evaluation"
        / "explanation_evaluation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    inputs = load_explanation_inputs(
        source_dir,
        reproduction_dir
    )

    evidence_lookup = build_evidence_lookup(
        inputs["original_contexts"],
        inputs["revised_contexts"],
        inputs["manifest"]
    )

    audit = evaluate_explanations(
        inputs["predictions"],
        evidence_lookup
    )

    summary = summarize_explanations(
        audit
    )

    correctness = summarize_by_correctness(
        audit
    )

    variability = evaluate_identical_prompts(
        inputs["predictions"],
        inputs["identical_prompts"]
    )

    outputs = {

        "explanation_citation_audit":
            audit,

        "explanation_citation_summary":
            summary,

        "correctness_explanation_summary":
            correctness,

        "identical_prompt_explanation_variability":
            variability,

    }

    for name, dataframe in outputs.items():

        dataframe.to_csv(
            output_dir / f"{name}.csv",
            index=False
        )

    variability_summary = {

        "comparisons": len(variability),

        "prediction_agreement_rate": float(
            variability[
                "prediction_agreement"
            ].mean()
        ),

        "exact_explanation_match_rate": float(
            variability[
                "exact_explanation_match"
            ].mean()
        ),

        "exact_limitations_match_rate": float(
            variability[
                "exact_limitations_match"
            ].mean()
        ),

        "citation_set_match_rate": float(
            variability[
                "citation_set_match"
            ].mean()
        ),

        "mean_citation_jaccard": float(
            variability[
                "citation_jaccard"
            ].mean()
        ),

    }

    with (
        output_dir
        / "explanation_variability_summary.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            variability_summary,
            file,
            indent=4
        )

    print("\nEXPLANATION EVALUATION SUMMARY")
    print("=" * 80)

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    print("\nEXPLANATION VERSUS CORRECTNESS")
    print("=" * 80)

    print(
        correctness.round(4).to_string(
            index=False
        )
    )

    print("\nIDENTICAL-PROMPT VARIABILITY")
    print("=" * 80)

    print(
        json.dumps(
            variability_summary,
            indent=4
        )
    )

    print("\nEvaluated explanations:", len(audit))

    print("Output directory:", output_dir)

    print(
        "\nPASS: Automated explanation "
        "evaluation completed."
    )

    return outputs