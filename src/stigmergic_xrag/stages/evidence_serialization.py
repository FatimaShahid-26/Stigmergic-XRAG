"""Exact original prompt, evidence serialization, response parser and cache key.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 135; execution_count=142
raw_feature_lookup = original_df.set_index(
    "company_id"
)

raw_quality_lookup = quality_df.set_index(
    "company_id"
)

historical_labels = retrieval_train_metadata.set_index(
    "company_id"
)["label"].to_dict()

FEATURE_LABELS = {
    "total_funding": "Documented funding (USD)",
    "funding_rounds": "Recorded funding rounds",
    "company_age": "Company age (years)",
    "funding_velocity": "Documented funding per year (USD)",
    "milestones": "Recorded milestones",
    "milestone_velocity": "Recorded milestones per year",
    "relationships": "Recorded relationships",
    "relationship_density": "Unique recorded people per year"
}


# Original notebook index 136; execution_count=143
COUNT_FEATURES = {
    "funding_rounds",
    "milestones",
    "relationships"
}

def format_feature_value(feature, value):

    if pd.isna(value):
        return None

    if feature in COUNT_FEATURES:
        return int(value)

    return round(float(value), 4)

def build_company_evidence(company_id):

    row = raw_feature_lookup.loc[company_id]

    quality = raw_quality_lookup.loc[company_id]

    evidence = {
        FEATURE_LABELS[feature]:
            format_feature_value(
                feature,
                row[feature]
            )
        for feature in ORIGINAL_FEATURES
    }

    evidence["Funding amount disclosure fraction"] = round(
        float(quality["funding_amount_coverage"]),
        4
    )

    return evidence


# Original notebook index 138; execution_count=146
SYSTEM_PROMPT = """
You are analyzing anonymized historical startup records.

The task is binary classification of startup outcomes
conditional on a documented resolved outcome within
36 months after the prediction cutoff.

SUCCESS means acquisition or IPO.
FAILURE means documented company closure.

Use only the supplied target features and historical
peer evidence.

Important rules:

1. Null values mean unknown information.
2. Zero recorded milestones or relationships does not
   establish that no actual activity occurred.
3. Documented funding may be incomplete.
4. Historical examples are selected evidence, not a
   representative estimate of population outcome rates.
5. Do not predict using a simple majority vote over peers.
6. Compare relevant similarities and differences.
7. Do not identify or guess company names.
8. Do not invent financial values, facts or evidence IDs.
9. Cite historical evidence IDs only when those records
   support your statements.
10. If no historical peers are supplied, reason from the
    target features alone.

Return exactly one JSON object in this format:

{
    "prediction": "SUCCESS or FAILURE",
    "explanation": "Concise evidence-based explanation",
    "cited_evidence": ["E01", "E02"],
    "limitations": "Relevant uncertainty or missing data"
}

Use an empty cited_evidence list when no historical
evidence is supplied.

Do not return markdown or text outside the JSON object.
""".strip()

def build_messages(query_id, method):

    target = build_company_evidence(query_id)

    if method == "ZeroShot":
        evidence = []

    else:
        evidence = context_lookup[
            (query_id, method)
        ]

    user_payload = {
        "target_startup": target,
        "historical_peers": evidence
    }

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": json.dumps(
                user_payload,
                ensure_ascii=False,
                allow_nan=False
            )
        }
    ]


# Original notebook index 142; execution_count=152
def parse_llm_response(content, method):

    if not content:
        raise ValueError("Empty model response")

    content = content.strip()

    if content.startswith("```"):

        lines = content.splitlines()

        if lines[-1].strip() == "```":
            content = "\n".join(lines[1:-1])

    result = json.loads(content)

    if not isinstance(result, dict):
        raise ValueError("Expected JSON object")

    required_fields = {
        "prediction",
        "explanation",
        "cited_evidence",
        "limitations"
    }

    if not required_fields.issubset(result):
        raise ValueError("Missing response fields")

    prediction = str(
        result["prediction"]
    ).strip().upper()

    if prediction not in ["SUCCESS", "FAILURE"]:
        raise ValueError("Invalid prediction")

    if not isinstance(result["explanation"], str):
        raise ValueError("Invalid explanation")

    if not isinstance(result["limitations"], str):
        raise ValueError("Invalid limitations")

    citations = result["cited_evidence"]

    if not isinstance(citations, list):
        raise ValueError("Invalid citation format")

    allowed_citations = (
        set() if method == "ZeroShot"
        else {
            f"E{i:02d}"
            for i in range(1, CONTEXT_K + 1)
        }
    )

    invalid_citations = [
        citation for citation in citations
        if not isinstance(citation, str)
        or citation not in allowed_citations
    ]

    return {

        "prediction_text": prediction,

        "prediction": int(
            prediction == "SUCCESS"
        ),

        "explanation": result["explanation"],

        "cited_evidence": citations,

        "limitations": result["limitations"],

        "invalid_citations": invalid_citations,

        "citation_ids_valid": (
            len(invalid_citations) == 0
        )
    }


# Original notebook index 167; execution_count=180
def get_request_cache_key_v2(query_id, method):

    request_config = {
        "cache_version": 2,
        "query_id": str(query_id),
        "method": str(method),
        "endpoint": LLM_BASE_URL,
        "model": LLM_MODEL,
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,
        "messages": build_messages(
            query_id,
            method
        )
    }

    return hashlib.sha256(
        json.dumps(
            request_config,
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()
