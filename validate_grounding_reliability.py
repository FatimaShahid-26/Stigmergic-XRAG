
import argparse
import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import cohen_kappa_score

import evaluate_claim_grounding as evaluator


# ============================================================
# 1. Configuration
# ============================================================

SEED = 42

PRIMARY_MODEL = "gemini-3.1-flash-lite"
SECONDARY_MODEL = "gemini-3.8-flash"

BASE_DIR = evaluator.FROZEN_DIR.parent

PRIMARY_DIR = (
    BASE_DIR / "claim_grounding_evaluation_v2"
)

VALIDATION_DIR = (
    BASE_DIR / "grounding_reliability_validation"
)

VALIDATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LABELS = [
    "SUPPORTED",
    "CONTRADICTED",
    "INSUFFICIENT_EVIDENCE",
    "NOT_ASSESSABLE"
]


# ============================================================
# 2. Load and verify primary experiment
# ============================================================

def load_primary_results():

    report = json.loads(
        (
            PRIMARY_DIR
            / "full_grounding_report.json"
        ).read_text(encoding="utf-8")
    )

    assert report["execution_complete"]

    assert report["evaluation_version"] == (
        "grounding_v2"
    )

    assert report["evaluator_model"] == PRIMARY_MODEL

    assert report["completed_responses"] == 180

    assert report["completed_claims"] == 2928

    prompt_hash = hashlib.sha256(
        evaluator.SYSTEM_PROMPT.encode("utf-8")
    ).hexdigest()

    assert (
        prompt_hash
        == report["system_prompt_sha256"]
    ), "The grounding rubric has changed."

    primary = pd.read_csv(
        PRIMARY_DIR / "full_claim_assessments.csv",
        keep_default_na=False
    )

    mapping = pd.read_csv(
        BASE_DIR
        / "private"
        / "private_review_mapping.csv",
        dtype={"query_id": str}
    )

    assert len(primary) == 2928

    assert len(mapping) == 180

    assert mapping["review_id"].is_unique

    assert mapping["query_id"].nunique() == 20

    assert mapping["method"].nunique() == 9

    assert not primary.duplicated(
        ["review_id", "claim_id"]
    ).any()

    assert not mapping.duplicated(
        ["query_id", "method"]
    ).any()

    assert set(primary["review_id"]) == set(
        mapping["review_id"]
    )

    assert (
        primary["assessment"]
        .value_counts()
        .to_dict()
        == report["assessment_counts"]
    )

    assert (
        primary["evaluator_model"]
        == PRIMARY_MODEL
    ).all()

    print("PASS: Primary evaluation verified.")

    return primary, mapping


# ============================================================
# 3. Freeze reliability sample
# ============================================================

def select_sample(mapping):

    rng = np.random.default_rng(SEED)

    companies = np.array(
        sorted(mapping["query_id"].unique())
    )

    methods = np.array(
        sorted(mapping["method"].unique())
    )

    companies = rng.permutation(companies)

    method_schedule = list(
        rng.permutation(methods)
    )

    method_schedule += list(
        rng.permutation(methods)
    )

    method_schedule += list(
        rng.choice(
            methods,
            size=2,
            replace=False
        )
    )

    rows = []

    for position, (company, method) in enumerate(
        zip(companies, method_schedule)
    ):

        selected = mapping.loc[
            (mapping["query_id"] == company)
            & (mapping["method"] == method)
        ]

        assert len(selected) == 1

        rows.append({
            "review_id":
                selected.iloc[0]["review_id"],

            "query_id":
                company,

            "method":
                method,

            "repeatability":
                True,

            "cross_model":
                position < 18
        })

    sample = pd.DataFrame(rows)

    assert len(sample) == 20

    assert sample["review_id"].is_unique

    assert sample["query_id"].is_unique

    cross = sample.loc[
        sample["cross_model"]
    ]

    assert len(cross) == 18

    assert (
        cross.groupby("method").size() == 2
    ).all()

    # Save sample without exposing method identities
    # in evaluator requests.

    manifest_path = (
        VALIDATION_DIR
        / "private_sample_selection.csv"
    )

    sample_csv = sample.to_csv(index=False)

    if manifest_path.exists():

        saved_sample = pd.read_csv(
            manifest_path,
            dtype={
                "review_id": str,
                "query_id": str,
                "method": str
            }
        )

        try:

            pd.testing.assert_frame_equal(
                saved_sample.reset_index(drop=True),
                sample.reset_index(drop=True),
                check_dtype=False
            )

        except AssertionError as exc:

            print("\nSAVED SAMPLE")
            print(saved_sample.to_string(index=False))

            print("\nREGENERATED SAMPLE")
            print(sample.to_string(index=False))

            raise AssertionError(
                "Reliability sample records differ:\n"
                + str(exc)
            ) from exc

        sample = saved_sample

        print(
            "PASS: Existing frozen sample recovered."
        )

    else:

        sample.to_csv(
            manifest_path,
            index=False,
            encoding="utf-8",
            lineterminator="\n"
        )

        print(
            "PASS: New reliability sample frozen."
        )

    print("PASS: Reliability sample verified.")

    return sample


# ============================================================
# 4. Agreement calculation
# ============================================================

def compare_assessments(
    primary,
    validation,
    output_dir
):

    paired = primary[
        [
            "review_id",
            "claim_id",
            "claim_text",
            "assessment"
        ]
    ].merge(
        validation[
            [
                "review_id",
                "claim_id",
                "claim_text",
                "assessment",
                "reason"
            ]
        ],
        on=["review_id", "claim_id"],
        suffixes=("_primary", "_validation"),
        validate="one_to_one"
    )

    assert len(paired) == len(validation)

    assert (
        paired["claim_text_primary"]
        == paired["claim_text_validation"]
    ).all()

    paired["exact_agreement"] = (
        paired["assessment_primary"]
        == paired["assessment_validation"]
    )

    assessable = paired.loc[
        (
            paired["assessment_primary"]
            != "NOT_ASSESSABLE"
        )
        &
        (
            paired["assessment_validation"]
            != "NOT_ASSESSABLE"
        )
    ].copy()

    assessable["primary_supported"] = (
        assessable["assessment_primary"]
        == "SUPPORTED"
    )

    assessable["validation_supported"] = (
        assessable["assessment_validation"]
        == "SUPPORTED"
    )

    agreement = (
        paired["exact_agreement"].mean()
    )

    binary_agreement = (
        assessable["primary_supported"]
        == assessable["validation_supported"]
    ).mean()

    kappa = cohen_kappa_score(
        paired["assessment_primary"],
        paired["assessment_validation"],
        labels=LABELS
    )

    binary_kappa = cohen_kappa_score(
        assessable["primary_supported"],
        assessable["validation_supported"]
    )

    confusion = pd.crosstab(
        paired["assessment_primary"],
        paired["assessment_validation"]
    ).reindex(
        index=LABELS,
        columns=LABELS,
        fill_value=0
    )

    response_rows = []

    for review_id, group in paired.groupby(
        "review_id"
    ):

        row = {
            "review_id": review_id,

            "claims": len(group),

            "exact_agreement": float(
                group["exact_agreement"].mean()
            )
        }

        for version in [
            "primary",
            "validation"
        ]:

            values = group[
                f"assessment_{version}"
            ]

            valid = values.loc[
                values != "NOT_ASSESSABLE"
            ]

            row[f"{version}_grounding"] = (
                float(
                    (valid == "SUPPORTED").mean()
                )
                if len(valid) else np.nan
            )

        row["grounding_difference"] = (
            row["validation_grounding"]
            - row["primary_grounding"]
        )

        response_rows.append(row)

    responses = pd.DataFrame(response_rows)

    disagreements = paired.loc[
        ~paired["exact_agreement"]
    ]

    def safe_float(value):

        return (
            float(value)
            if np.isfinite(value)
            else None
        )

    summary = {
        "paired_responses":
            int(paired["review_id"].nunique()),

        "paired_claims":
            len(paired),

        "exact_agreements":
            int(paired["exact_agreement"].sum()),

        "exact_agreement":
            safe_float(agreement),

        "cohen_kappa":
            safe_float(kappa),

        "jointly_assessable_claims":
            len(assessable),

        "binary_supported_agreement":
            safe_float(binary_agreement),

        "binary_cohen_kappa":
            safe_float(binary_kappa),

        "mean_response_agreement":
            safe_float(
                responses["exact_agreement"].mean()
            ),

        "primary_mean_grounding":
            safe_float(
                responses["primary_grounding"].mean()
            ),

        "validation_mean_grounding":
            safe_float(
                responses[
                    "validation_grounding"
                ].mean()
            ),

        "mean_grounding_difference":
            safe_float(
                responses["grounding_difference"]
                .mean()
            ),

        "mean_absolute_grounding_difference":
            safe_float(
                responses["grounding_difference"]
                .abs()
                .mean()
            ),

        "disagreement_count":
            len(disagreements),

        "independent_human_validation":
            False
    }

    paired.to_csv(
        output_dir / "paired_assessments.csv",
        index=False
    )

    responses.to_csv(
        output_dir / "response_agreement.csv",
        index=False
    )

    disagreements.to_csv(
        output_dir / "disagreements.csv",
        index=False
    )

    confusion.to_csv(
        output_dir / "confusion_matrix.csv"
    )

    print("\nRELIABILITY CONFUSION MATRIX")
    print("=" * 80)
    print(confusion.to_string())

    return summary


# ============================================================
# 5. Execute validation
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["repeat", "cross"],
        required=True
    )

    parser.add_argument(
        "--api-budget",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if args.api_budget < 0:

        parser.error(
            "API budget must be non-negative."
        )

    # Verify original frozen inputs before switching
    # the model configuration.

    lookup, inventory, manifest = (
        evaluator.load_inputs()
    )

    primary, mapping = load_primary_results()

    original_claims = primary[
        [
            "review_id",
            "claim_id",
            "claim_text"
        ]
    ].merge(
        inventory[
            [
                "review_id",
                "claim_id",
                "claim_text"
            ]
        ],
        on=["review_id", "claim_id"],
        suffixes=("_primary", "_frozen"),
        validate="one_to_one"
    )

    assert len(original_claims) == 2928

    assert (
        original_claims["claim_text_primary"]
        == original_claims["claim_text_frozen"]
    ).all()

    sample = select_sample(mapping)

    if args.mode == "repeat":

        selected = sample

        model = PRIMARY_MODEL

    else:

        selected = sample.loc[
            sample["cross_model"]
        ]

        model = SECONDARY_MODEL

    review_ids = sorted(
        selected["review_id"].tolist()
    )

    output_dir = (
        VALIDATION_DIR / args.mode
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Separate caches are essential.
    # Repeatability requires fresh model responses,
    # not recovery of the primary assessments.

    evaluator.MODEL = model

    evaluator.OUTPUT_DIR = output_dir

    evaluator.CACHE_PATH = (
        output_dir / "validation_cache.jsonl"
    )

    print("\nGROUNDING RELIABILITY VALIDATION")
    print("=" * 80)

    print("Mode:", args.mode)
    print("Evaluator:", model)
    print("Responses:", len(review_ids))
    print("API budget:", args.api_budget)
    print("Cache:", evaluator.CACHE_PATH)

    expected_claims = int(
        inventory["review_id"]
        .isin(review_ids)
        .sum()
    )

    print("Expected claims:", expected_claims)

    completed, attempts, failures = (
        evaluator.run_evaluation(
            lookup,
            inventory,
            review_ids,
            args.api_budget
        )
    )

    evaluator.save_reports(
        completed,
        attempts,
        failures,
        inventory,
        review_ids,
        "all"
    )

    if not completed:

        print("\nNo validation assessments available.")

        print("New API attempts:", attempts)

        return

    validation = pd.read_csv(
        output_dir / "full_claim_assessments.csv",
        keep_default_na=False
    )

    summary = compare_assessments(
        primary,
        validation,
        output_dir
    )

    summary.update({
        "validation_mode": args.mode,

        "primary_model": PRIMARY_MODEL,

        "validation_model": model,

        "expected_responses":
            len(review_ids),

        "expected_claims":
            expected_claims,

        "new_api_attempts":
            attempts,

        "seed": SEED,

        "execution_complete": (
            len(completed) == len(review_ids)
            and len(validation) == expected_claims
        ),

        "exploratory": True
    })

    (
        output_dir / "reliability_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\nRELIABILITY SUMMARY")
    print("=" * 80)

    print(json.dumps(summary, indent=2))

    print("\nOutput directory:", output_dir)


if __name__ == "__main__":

    main()
