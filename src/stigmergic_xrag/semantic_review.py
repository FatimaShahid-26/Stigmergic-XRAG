import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline import read_jsonl


REVIEW_SEED = 42

REVIEW_SAMPLE_ALLOCATION = {
    0: 11,
    1: 9,
}

EXPECTED_METHOD_COUNT = 9


# ============================================================
# 1. Select matched companies
# ============================================================

def select_review_companies(records):

    metadata = pd.DataFrame([

        {
            "query_id": record["query_id"],
            "actual_label": record["actual_label"],
            "method": record["method"],
        }

        for record in records

    ])

    assert len(metadata) == 522

    assert not metadata.duplicated(
        ["query_id", "method"]
    ).any()

    assert metadata.groupby(
        "query_id"
    ).size().eq(EXPECTED_METHOD_COUNT).all()

    assert metadata.groupby(
        "query_id"
    )["actual_label"].nunique().eq(1).all()

    companies = (
        metadata[
            ["query_id", "actual_label"]
        ]
        .drop_duplicates()
        .sort_values("query_id")
        .reset_index(drop=True)
    )

    assert len(companies) == 58

    rng = np.random.default_rng(
        REVIEW_SEED
    )

    selected = []

    for label, sample_size in (
        REVIEW_SAMPLE_ALLOCATION.items()
    ):

        eligible = companies.loc[

            companies["actual_label"] == label,

            "query_id"

        ].to_numpy()

        assert len(eligible) >= sample_size

        sampled = rng.choice(

            eligible,

            size=sample_size,

            replace=False

        )

        selected.extend(sampled.tolist())

    assert len(selected) == 20

    assert len(set(selected)) == 20

    return sorted(selected)


# ============================================================
# 2. Create randomized review records
# ============================================================

def build_blinded_records(
    records,
    selected_companies
):

    selected_set = set(
        selected_companies
    )

    selected = [

        record

        for record in records

        if record["query_id"] in selected_set

    ]

    assert len(selected) == 180

    selected = sorted(

        selected,

        key=lambda record: (
            record["query_id"],
            record["method"]
        )

    )

    rng = np.random.default_rng(
        REVIEW_SEED + 1
    )

    order = rng.permutation(
        len(selected)
    )

    review_records = []
    private_mapping = []

    for index, position in enumerate(
        order,
        start=1
    ):

        record = selected[position]

        review_id = f"REV{index:04d}"

        # Reviewer-facing information only.
        review_records.append({

            "review_id":
                review_id,

            "target_startup":
                record["target_startup"],

            "historical_peers":
                record["historical_peers"],

            "model_prediction":
                record["prediction_text"],

            "explanation":
                record["explanation"],

            "cited_evidence":
                record["cited_evidence"],

            "limitations":
                record["limitations"],

        })

        # Private experimental mapping.
        private_mapping.append({

            "review_id":
                review_id,

            "query_id":
                record["query_id"],

            "method":
                record["method"],

            "actual_label":
                record["actual_label"],

            "prediction":
                record["prediction"],

            "prediction_correct": (

                record["prediction"]

                == record["actual_label"]

            ),

            "cache_key":
                record["cache_key"],

        })

    return (

        review_records,

        pd.DataFrame(private_mapping)

    )


# ============================================================
# 3. Verify blinded review dataset
# ============================================================

def validate_review_dataset(
    review_records,
    private_mapping
):

    assert len(review_records) == 180

    assert len(private_mapping) == 180

    assert private_mapping[
        "review_id"
    ].is_unique

    assert private_mapping[
        "query_id"
    ].nunique() == 20

    assert private_mapping.groupby(
        "method"
    ).size().eq(20).all()

    assert private_mapping.groupby(
        "query_id"
    ).size().eq(9).all()

    assert not private_mapping.duplicated(
        ["query_id", "method"]
    ).any()

    forbidden_fields = {

        "query_id",

        "method",

        "actual_label",

        "prediction_correct",

        "cache_key",

        "inference_source",

        "requires_priority_review",

    }

    for record in review_records:

        assert not (
            forbidden_fields & set(record)
        )

        assert len(
            record["historical_peers"]
        ) in {0, 10}

    assert sum(

        len(record["historical_peers"]) == 0

        for record in review_records

    ) == 20

    companies = private_mapping[

        ["query_id", "actual_label"]

    ].drop_duplicates()

    observed_distribution = (

        companies["actual_label"]

        .value_counts()

        .to_dict()

    )

    assert observed_distribution == (
        REVIEW_SAMPLE_ALLOCATION
    )

    print(
        "PASS: Paired and blinded "
        "review dataset verified."
    )


# ============================================================
# 4. Reviewer-facing CSV
# ============================================================

def build_reviewer_table(review_records):

    rows = []

    for record in review_records:

        rows.append({

            "review_id":
                record["review_id"],

            "model_prediction":
                record["model_prediction"],

            "target_features": json.dumps(

                record["target_startup"],

                ensure_ascii=False,

                indent=2

            ),

            "historical_peers": json.dumps(

                record["historical_peers"],

                ensure_ascii=False,

                indent=2

            ),

            "explanation":
                record["explanation"],

            "cited_evidence": json.dumps(

                record["cited_evidence"]

            ),

            "limitations":
                record["limitations"],

        })

    return pd.DataFrame(rows)


# ============================================================
# 5. Annotation templates
# ============================================================

def create_annotation_template(
    review_records,
    reviewer_id,
    output_path
):

    rows = []

    for record in review_records:

        rows.append({

            "review_id":
                record["review_id"],

            "reviewer_id":
                reviewer_id,

            "claim_id": "",

            "response_field": "",

            "claim_text": "",

            "claim_category": "",

            "assessment": "",

            "supporting_evidence_ids": "",

            "evidence_details": "",

            "reasoning_notes": "",

        })

    # Do not overwrite completed or partial annotations.
    if output_path.exists():

        print(
            "Preserved existing annotation file:",
            output_path.name
        )

        return

    pd.DataFrame(rows).to_csv(

        output_path,

        index=False,

        encoding="utf-8-sig"

    )


# ============================================================
# 6. Reviewer instructions
# ============================================================

ANNOTATION_GUIDELINES = """
STIGMERGIC-XRAG SEMANTIC FAITHFULNESS REVIEW

TASK DEFINITION
SUCCESS means documented acquisition or IPO.
FAILURE means documented company closure.
The prediction task is conditional on a documented
resolved outcome within 36 months.

REVIEW PROCEDURE

1. Read the supplied target features.
2. Read the historical peers, if any.
3. Read the explanation and limitation statement.
4. Split both fields into atomic claims.
5. Add one annotation row per claim.
6. Assign a unique claim_id within each review_id.
7. Identify the response_field as explanation or limitations.
8. Select a claim category.
9. Assign an assessment.
10. Record the supporting or contradicting evidence.
11. Provide a brief justification.

CLAIM CATEGORIES

NUMERICAL
HISTORICAL_OUTCOME
COMPARATIVE
MISSING_DATA
BUSINESS_ATTRIBUTE
INFERENCE
OTHER

ASSESSMENT LABELS

SUPPORTED:
Directly supported by supplied evidence or a valid
and justified calculation.

CONTRADICTED:
Inconsistent with the supplied evidence.

INSUFFICIENT_EVIDENCE:
Cannot be established using the supplied evidence.

NOT_ASSESSABLE:
A statement that does not constitute an assessable
factual or evidential claim.

IMPORTANT RULES

- Null means unknown, not zero.
- Zero recorded activity does not prove that no
  actual activity occurred.
- Documented funding may be incomplete.
- Do not use external company information.
- Do not infer the actual target outcome.
- The historical peers are selected examples, not
  a representative population sample.
- Verify both the value and its attributed feature.
- Verify both the evidence ID and its claimed outcome.
- Reasonable rounding is acceptable.
- Valid calculations from supplied values are acceptable.
- Profitability and capital efficiency cannot be
  established from funding figures alone.
- A cautious prediction is not a factual assertion
  that the predicted future outcome has occurred.
- Do not judge an explanation based on whether
  you agree with the predicted class.
- Record uncertain interpretations in reasoning_notes.
- Review independently without consulting other reviewers.

ANNOTATION FORMAT

Create one row per atomic claim.
Repeat the review_id and reviewer_id for additional claims.

For supporting_evidence_ids:
Use TARGET for target features.
Use E01, E02, etc. for historical peers.
Use NONE when no supporting evidence is available.

Do not inspect the private experimental mapping.
""".strip()


# ============================================================
# 7. Generate review package
# ============================================================

def run_semantic_review_preparation(
    reproduction_dir
):

    semantic_dir = (

        Path(reproduction_dir)

        / "results"

        / "revised_evaluation"

        / "semantic_evaluation"

    )

    review_dir = (
        semantic_dir / "human_review"
    )

    public_dir = (
        review_dir / "reviewer_package"
    )

    private_dir = (
        review_dir / "private"
    )

    public_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    private_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    records = read_jsonl(

        semantic_dir

        / "verified_semantic_inputs.jsonl"

    )

    assert len(records) == 522

    assert all(

        record["cache_hash_verified"]

        and record["response_verified"]

        for record in records

    )

    selected_companies = (
        select_review_companies(records)
    )

    review_records, private_mapping = (
        build_blinded_records(

            records,

            selected_companies

        )
    )

    validate_review_dataset(

        review_records,

        private_mapping

    )

    serialized = "".join(

        json.dumps(

            record,

            ensure_ascii=False,

            allow_nan=False

        ) + "\n"

        for record in review_records

    )

    dataset_hash = hashlib.sha256(

        serialized.encode("utf-8")

    ).hexdigest()

    manifest_path = (

        private_dir

        / "review_manifest.json"

    )

    # Prevent accidental changes to an existing review.
    if manifest_path.exists():

        old_manifest = json.loads(

            manifest_path.read_text(
                encoding="utf-8"
            )

        )

        if (

            old_manifest["review_dataset_sha256"]

            != dataset_hash

        ):

            raise RuntimeError(

                "Review dataset has changed. "
                "Do not overwrite an existing study."

            )

    (

        public_dir

        / "blinded_review_dataset.jsonl"

    ).write_text(

        serialized,

        encoding="utf-8",

        newline="\n"

    )

    reviewer_table = build_reviewer_table(
        review_records
    )

    reviewer_table.to_csv(

        public_dir

        / "blinded_review_dataset.csv",

        index=False,

        encoding="utf-8-sig"

    )

    private_mapping.to_csv(

        private_dir

        / "private_review_mapping.csv",

        index=False

    )

    for reviewer_id in ["R1", "R2"]:

        create_annotation_template(

            review_records,

            reviewer_id,

            public_dir

            / f"annotations_{reviewer_id}.csv"

        )

    (

        public_dir

        / "annotation_guidelines.txt"

    ).write_text(

        ANNOTATION_GUIDELINES,

        encoding="utf-8"

    )

    manifest = {

        "available_companies": 58,

        "sampled_companies": 20,

        "sampled_explanations": 180,

        "methods": 9,

        "sampling_seed": REVIEW_SEED,

        "review_order_seed":
            REVIEW_SEED + 1,

        "sampled_failures": 11,

        "sampled_successes": 9,

        "selected_company_ids":
            selected_companies,

        "review_dataset_sha256":
            dataset_hash,

        "sampling_strategy":
            "outcome_stratified_random",

        "evaluation_status":
            "exploratory",

        "reviewers_planned": 2,

    }

    manifest_path.write_text(

        json.dumps(
            manifest,
            indent=4
        ),

        encoding="utf-8"

    )

    print("\nSEMANTIC REVIEW SAMPLE")
    print("=" * 80)

    print(

        private_mapping.groupby(
            "method"
        ).size().to_string()

    )

    print(
        "\nSampled companies:",
        len(selected_companies)
    )

    print("Sampled failures: 11")
    print("Sampled successes: 9")

    print(
        "Sampled explanations:",
        len(review_records)
    )

    print("Reviewer templates: 2")

    print(
        "Review dataset SHA256:",
        dataset_hash
    )

    print(
        "Reviewer package:",
        public_dir
    )

    print(
        "Private mapping:",
        private_dir
    )

    print("New API calls: 0")

    print(
        "\nPASS: Blinded semantic "
        "review dataset generated."
    )

    return review_records, private_mapping