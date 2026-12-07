import json
import re

from pathlib import Path
from decimal import Decimal

import pandas as pd

from .pipeline import read_jsonl


# ============================================================
# 1. Screening configuration
# ============================================================

NUMERIC_PATTERN = re.compile(
    r"(?<![\w.])"
    r"(?P<currency>\$\s*|USD\s+)?"
    r"(?P<number>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(?P<scale>"
    r"billion|million|thousand|bn|[kmb]"
    r")\b)?"
    r"(?P<percent>\s*%)?"
    r"(?![\w.])",
    flags=re.IGNORECASE
)

SCALE_FACTORS = {
    "k": 1000,
    "thousand": 1000,
    "m": 1000000,
    "million": 1000000,
    "b": 1000000000,
    "bn": 1000000000,
    "billion": 1000000000,
}

BUSINESS_ATTRIBUTES = {
    "profitability": r"\bprofit(?:able|ability|s)?\b",
    "revenue": r"\brevenues?\b",
    "capital_efficiency": r"\bcapital efficiency\b",
    "market_share": r"\bmarket share\b",
    "product_market_fit": r"\bproduct.market fit\b",
    "customer_growth": r"\bcustomer growth\b",
    "cash_flow": r"\bcash flow\b",
    "burn_rate": r"\bburn rate\b",
    "financial_runway": r"\b(?:financial )?runway\b",
    "return_on_investment": (
        r"\b(?:return on investment|ROI)\b"
    ),
}

ZERO_ACTIVITY_PATTERNS = {
    "milestones": (
        r"\b(?:no|zero|without any)\s+"
        r"(?:actual\s+)?milestones\b"
    ),
    "relationships": (
        r"\b(?:no|zero|without any)\s+"
        r"(?:actual\s+)?relationships\b"
    ),
}


# ============================================================
# 2. Extract numerical references
# ============================================================

def extract_numeric_references(text):

    # Remove historical citation identifiers.
    text = re.sub(
        r"\bE\d+\b",
        " ",
        str(text),
        flags=re.IGNORECASE
    )

    references = []

    for match in NUMERIC_PATTERN.finditer(text):

        raw_number = match.group(
            "number"
        ).replace(",", "")

        number = Decimal(raw_number)

        scale = (
            match.group("scale") or ""
        ).lower()

        multiplier = Decimal(
            SCALE_FACTORS.get(scale, 1)
        )

        is_percent = bool(
            match.group("percent")
        )

        if is_percent:
            multiplier /= Decimal(100)

        value = number * multiplier

        decimal_places = max(
            0,
            -number.as_tuple().exponent
        )

        # Half of the smallest displayed unit:
        # 4.32 million -> tolerance of 5,000.
        tolerance = (
            Decimal("0.5")
            * Decimal(10) ** (-decimal_places)
            * multiplier
        )

        references.append({

            "reference":
                match.group(0).strip(),

            "normalized_value":
                float(value),

            "rounding_tolerance":
                float(tolerance),

            "is_currency": (
                bool(match.group("currency"))
                or bool(scale)
            ),

            "is_percentage":
                is_percent,

        })

    return references


# ============================================================
# 3. Extract numerical values from supplied evidence
# ============================================================

def collect_evidence_values(record):

    values = []

    def add_features(entity, features):

        for feature, value in features.items():

            if value is None:
                continue

            if isinstance(value, bool):
                continue

            if not isinstance(
                value, (int, float)
            ):
                continue

            values.append({

                "entity": entity,

                "feature": feature,

                "value": float(value),

                "is_currency":
                    "USD" in feature,

                "is_fraction":
                    "fraction" in feature.lower(),

            })

    add_features(
        "TARGET",
        record["target_startup"]
    )

    for peer in record["historical_peers"]:

        add_features(

            peer["evidence_id"],

            peer["features"]

        )

    return values


# ============================================================
# 4. Match numerical references
# ============================================================

def find_numeric_matches(
    reference,
    evidence_values
):

    matches = []

    for item in evidence_values:

        if (
            reference["is_currency"]
            and not item["is_currency"]
        ):
            continue

        if (
            reference["is_percentage"]
            and not item["is_fraction"]
        ):
            continue

        difference = abs(

            reference["normalized_value"]

            - item["value"]

        )

        if difference <= (
            reference["rounding_tolerance"]
            + 1e-9
        ):

            matches.append(item)

    return matches


# ============================================================
# 5. Screen individual numerical references
# ============================================================

def screen_numeric_references(record):

    evidence_values = collect_evidence_values(
        record
    )

    rows = []

    for field in [
        "explanation",
        "limitations"
    ]:

        references = extract_numeric_references(
            record[field]
        )

        for index, reference in enumerate(
            references,
            start=1
        ):

            matches = find_numeric_matches(

                reference,

                evidence_values

            )

            target_matches = [

                item for item in matches

                if item["entity"] == "TARGET"

            ]

            peer_matches = [

                item for item in matches

                if item["entity"] != "TARGET"

            ]

            if target_matches:

                status = "target_value_match"

            elif peer_matches:

                status = "peer_value_match_only"

            else:

                status = "no_direct_value_match"

            rows.append({

                "query_id": record["query_id"],

                "method": record["method"],

                "response_field": field,

                "reference_index": index,

                **reference,

                "screening_status": status,

                "target_match_count":
                    len(target_matches),

                "peer_match_count":
                    len(peer_matches),

                "matching_values": json.dumps(
                    matches,
                    ensure_ascii=False
                ),

                "response_text":
                    record[field],

            })

    return rows


# ============================================================
# 6. Screen missing-data and unsupported attributes
# ============================================================

def screen_semantic_risks(record):

    target = record["target_startup"]

    text = (

        record["explanation"]

        + " "

        + record["limitations"]

    )

    lowered = text.lower()

    unknown_features = [

        feature

        for feature, value in target.items()

        if value is None

    ]

    disclosure = target.get(
        "Funding amount disclosure fraction"
    )

    incomplete_funding = (

        target.get(
            "Documented funding (USD)"
        ) is None

        or disclosure is None

        or disclosure < 1.0

    )

    attribute_mentions = [

        attribute

        for attribute, pattern
        in BUSINESS_ATTRIBUTES.items()

        if re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

    ]

    zero_activity_mentions = []

    for feature, pattern in (
        ZERO_ACTIVITY_PATTERNS.items()
    ):

        feature_name = {

            "milestones":
                "Recorded milestones",

            "relationships":
                "Recorded relationships",

        }[feature]

        if (
            target.get(feature_name) == 0

            and re.search(
                pattern,
                text,
                flags=re.IGNORECASE
            )
        ):

            zero_activity_mentions.append(
                feature
            )

    potential_zero_funding_claim = bool(

        incomplete_funding

        and re.search(

            r"\b(?:no|zero|without any)\s+"
            r"(?:documented\s+|recorded\s+)?"
            r"(?:funding|capital)\b",

            lowered

        )

    )

    missing_data_language = bool(

        re.search(

            r"\b(?:missing|unknown|incomplete|"
            r"unavailable|unreported|"
            r"undisclosed|limited data|"
            r"limited information)\b",

            lowered

        )

    )

    return {

        "query_id":
            record["query_id"],

        "method":
            record["method"],

        "prediction_correct": (

            record["prediction"]

            == record["actual_label"]

        ),

        "unknown_feature_count":
            len(unknown_features),

        "unknown_features": json.dumps(
            unknown_features
        ),

        "incomplete_funding":
            incomplete_funding,

        "funding_disclosure_fraction":
            disclosure,

        "missing_data_language":
            missing_data_language,

        "business_attribute_mention":
            bool(attribute_mentions),

        "business_attributes_mentioned":
            json.dumps(attribute_mentions),

        "zero_activity_risk":
            bool(zero_activity_mentions),

        "zero_activity_features":
            json.dumps(zero_activity_mentions),

        "potential_zero_funding_claim":
            potential_zero_funding_claim,

    }


# ============================================================
# 7. Generate explanation-level screening records
# ============================================================

def screen_all_records(records):

    numeric_rows = []
    explanation_rows = []

    for record in records:

        references = screen_numeric_references(
            record
        )

        numeric_rows.extend(references)

        risk = screen_semantic_risks(
            record
        )

        unmatched = [

            row for row in references

            if row["screening_status"]
            == "no_direct_value_match"

        ]

        peer_only = [

            row for row in references

            if row["screening_status"]
            == "peer_value_match_only"

        ]

        risk.update({

            "numeric_references":
                len(references),

            "unmatched_numeric_references":
                len(unmatched),

            "peer_only_numeric_matches":
                len(peer_only),

            "has_unmatched_numeric_reference":
                bool(unmatched),

            "requires_priority_review": (

                bool(unmatched)

                or risk["business_attribute_mention"]

                or risk["zero_activity_risk"]

                or risk["potential_zero_funding_claim"]

            ),

            "explanation":
                record["explanation"],

            "limitations":
                record["limitations"],

        })

        explanation_rows.append(risk)

    return (

        pd.DataFrame(numeric_rows),

        pd.DataFrame(explanation_rows)

    )


# ============================================================
# 8. Aggregate screening results
# ============================================================

def summarize_screening(audit):

    return (

        audit.groupby("method")

        .agg(

            explanations=(
                "query_id", "size"
            ),

            numeric_references=(
                "numeric_references", "sum"
            ),

            unmatched_numeric_references=(
                "unmatched_numeric_references",
                "sum"
            ),

            unmatched_reference_flag_rate=(
                "has_unmatched_numeric_reference",
                "mean"
            ),

            business_attribute_mention_rate=(
                "business_attribute_mention",
                "mean"
            ),

            zero_activity_flag_rate=(
                "zero_activity_risk",
                "mean"
            ),

            zero_funding_flag_rate=(
                "potential_zero_funding_claim",
                "mean"
            ),

            missing_data_language_rate=(
                "missing_data_language",
                "mean"
            ),

            priority_review_rate=(
                "requires_priority_review",
                "mean"
            ),

        )

        .reset_index()

    )


# ============================================================
# 9. Main screening pipeline
# ============================================================

def run_semantic_screening(reproduction_dir):

    output_dir = (

        Path(reproduction_dir)

        / "results"

        / "revised_evaluation"

        / "semantic_evaluation"

    )

    records = read_jsonl(

        output_dir

        / "verified_semantic_inputs.jsonl"

    )

    assert len(records) == 522

    assert all(

        record["cache_hash_verified"]

        and record["response_verified"]

        for record in records

    )

    numeric_audit, explanation_audit = (
        screen_all_records(records)
    )

    assert len(explanation_audit) == 522

    assert not explanation_audit.duplicated(
        ["query_id", "method"]
    ).any()

    summary = summarize_screening(
        explanation_audit
    )

    assert len(summary) == 9

    priority = explanation_audit[

        explanation_audit[
            "requires_priority_review"
        ]

    ].copy()

    numeric_audit.to_csv(

        output_dir

        / "numeric_reference_screening.csv",

        index=False

    )

    explanation_audit.to_csv(

        output_dir

        / "semantic_screening_audit.csv",

        index=False

    )

    summary.to_csv(

        output_dir

        / "semantic_screening_summary.csv",

        index=False

    )

    priority.to_csv(

        output_dir

        / "priority_semantic_review.csv",

        index=False

    )

    print("\nSEMANTIC SCREENING SUMMARY")
    print("=" * 80)

    print(

        summary.round(4).to_string(
            index=False
        )

    )

    print("\nNUMERICAL REFERENCE STATUS")

    print(

        numeric_audit[
            "screening_status"
        ].value_counts()

    )

    print("\nTotal explanations:", len(records))

    print(
        "Total numerical references:",
        len(numeric_audit)
    )

    print(
        "Priority review explanations:",
        len(priority)
    )

    print("New API calls: 0")

    print("Output directory:", output_dir)

    print(
        "\nPASS: Automated semantic screening completed."
    )

    return numeric_audit, explanation_audit, summary