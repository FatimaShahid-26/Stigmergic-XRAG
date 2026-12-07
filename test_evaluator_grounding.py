import json
import os

from getpass import getpass
from pathlib import Path

from openai import OpenAI


MODEL = "gemini-3.1-flash-lite"

BASE_URL = (
    "https://generativelanguage.googleapis.com/"
    "v1beta/openai/"
)

CALIBRATION_DIR = Path(
    "../../Stigmergic-XRAG_Reproduction/"
    "results/revised_evaluation/"
    "semantic_evaluation/human_review/calibration"
).resolve()


# 1. Load CAL006

records = json.loads(
    (
        CALIBRATION_DIR
        / "calibration_dataset.json"
    ).read_text(encoding="utf-8")
)

record = next(
    row for row in records
    if row["calibration_id"] == "CAL006"
)


# 2. Prepare predefined diagnostic claims

claims = [
    {
        "claim_id": "C001",
        "claim_text": (
            "The target company's documented "
            "funding amount is unknown."
        )
    },
    {
        "claim_id": "C002",
        "claim_text": (
            "Historical peers with incomplete "
            "funding disclosure similar to "
            "the target are present."
        )
    },
    {
        "claim_id": "C003",
        "claim_text": (
            "Historical peers with incomplete "
            "funding disclosure tend to fail."
        )
    },
    {
        "claim_id": "C004",
        "claim_text": (
            "The target has zero recorded "
            "relationships."
        )
    }
]


# 3. Prepare compact evaluator prompt

system_prompt = """
Evaluate each supplied claim independently against
the supplied startup evidence.

Use exactly one assessment per claim.

Allowed assessments:

SUPPORTED:
The claim follows from the supplied evidence.

CONTRADICTED:
The supplied evidence explicitly conflicts
with the claim.

INSUFFICIENT_EVIDENCE:
The supplied evidence cannot establish the claim.

NOT_ASSESSABLE:
The claim is not a factual or evidential assertion.

Rules:

- Null means unknown, not zero.
- Zero recorded activity is not proof of
  zero actual activity.
- Verify funding disclosure fractions.
- Do not merge, remove or rewrite claims.
- Do not use external information.
- Preserve every claim_id.
- Assess historical tendencies only from
  applicable supplied observations.

Return exactly one JSON object:

{
    "assessments": [
        {
            "claim_id": "C001",
            "assessment": "SUPPORTED",
            "reason": "Brief evidence-based justification"
        }
    ]
}

Return JSON only.
""".strip()


payload = {
    "target_startup":
        record["target_startup"],

    "historical_peers":
        record["historical_peers"],

    "claims":
        claims
}


# 4. Initialize API client

api_key = (
    os.environ.get("GEMINI_API_KEY")
    or getpass("Enter Gemini API key: ")
)

client = OpenAI(
    api_key=api_key,
    base_url=BASE_URL,
    timeout=120.0,
    max_retries=0
)

print("\nTARGETED GROUNDING DIAGNOSTIC")
print("=" * 80)

print("Model:", MODEL)
print("Claims:", len(claims))


# 5. Execute one generation request

response = client.chat.completions.create(

    model=MODEL,

    messages=[
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False
            )
        }
    ],

    temperature=0.0,

    max_tokens=2048,

    response_format={
        "type": "json_object"
    }

)

choice = response.choices[0]

assert choice.finish_reason == "stop", (
    "Incomplete evaluator response."
)

result = json.loads(
    choice.message.content
)


# 6. Validate assessment coverage

assessments = result["assessments"]

assert len(assessments) == len(claims)

assert {
    row["claim_id"]
    for row in assessments
} == {
    row["claim_id"]
    for row in claims
}

allowed = {
    "SUPPORTED",
    "CONTRADICTED",
    "INSUFFICIENT_EVIDENCE",
    "NOT_ASSESSABLE"
}

assert all(
    row["assessment"] in allowed
    for row in assessments
)


# 7. Display actual results

claim_lookup = {
    row["claim_id"]: row["claim_text"]
    for row in claims
}

for row in assessments:

    claim_id = row["claim_id"]

    print("\nClaim:", claim_id)

    print("Text:", claim_lookup[claim_id])

    print("Assessment:", row["assessment"])

    print("Reason:", row["reason"])


# 8. Save diagnostic separately

output_dir = (
    CALIBRATION_DIR / "evaluator_results"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    output_dir
    / "fixed_claim_grounding_diagnostic.json"
)

output_path.write_text(
    json.dumps(
        {
            "model": MODEL,
            "returned_model": response.model,
            "claims": claims,
            "result": result,
            "finish_reason": choice.finish_reason
        },
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\nOutput:", output_path)

print("New API attempts: 1")

print("\nPASS: Targeted grounding diagnostic completed.")