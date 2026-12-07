import json
import traceback

from collections import Counter

from validate_claim_segmentation import (
    CACHE_PATH,
    load_inputs,
    build_request,
    parse_response
)


REVIEW_ID = "REV0009"


# 1. Load original inputs

lookup, inventory, inventory_hash = load_inputs()

record = lookup[REVIEW_ID]

claims_df = inventory.loc[
    inventory["review_id"] == REVIEW_ID
]

claims, messages, cache_key = build_request(
    record,
    claims_df
)


# 2. Recover failed API response

errors = [
    json.loads(line)
    for line in CACHE_PATH.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

errors = [
    row for row in errors
    if row["review_id"] == REVIEW_ID
    and row["status"] == "error"
    and row["cache_key"] == cache_key
]

assert errors, "No matching failed response found."

failed = errors[-1]

raw = failed["raw_response"]

print("\nFAILURE DIAGNOSTIC")
print("=" * 80)

print("Review ID:", REVIEW_ID)
print("Error type:", failed["error_type"])
print("Expected claims:", len(claims))
print("Raw response available:", bool(raw))

assert raw, "Failed response is empty."


# 3. Inspect returned JSON

parsed = json.loads(raw)

decisions = parsed.get("decisions", [])

expected_ids = {
    row["claim_id"]
    for row in claims
}

observed_ids = [
    row["claim_id"]
    for row in decisions
]

duplicates = [
    claim_id
    for claim_id, count
    in Counter(observed_ids).items()
    if count > 1
]

print("\nCLAIM COVERAGE")
print("=" * 80)

print("Expected decisions:", len(expected_ids))
print("Returned decisions:", len(observed_ids))

print(
    "Missing IDs:",
    sorted(expected_ids - set(observed_ids))
)

print(
    "Unexpected IDs:",
    sorted(set(observed_ids) - expected_ids)
)

print("Duplicate IDs:", duplicates)

print(
    "Action counts:",
    dict(
        Counter(
            row["action"]
            for row in decisions
        )
    )
)


# 4. Inspect replacement claims

print("\nREPLACEMENT CLAIMS")
print("=" * 80)

for decision in decisions:

    action = decision["action"]

    replacements = decision.get(
        "replacement_claims", []
    )

    if action != "KEEP" or replacements:

        print(
            json.dumps(
                decision,
                indent=2,
                ensure_ascii=False
            )
        )


# 5. Inspect missing claim proposals

print("\nMISSING CLAIM PROPOSALS")
print("=" * 80)

for claim in parsed.get("missing_claims", []):

    print(
        json.dumps(
            claim,
            indent=2,
            ensure_ascii=False
        )
    )

    field = claim.get("response_field")

    quote = claim.get("source_quote", "")

    print(
        "Exact source quote match:",
        bool(quote)
        and quote in record.get(field, "")
    )


# 6. Reproduce exact validation error

print("\nREPRODUCING VALIDATION ERROR")
print("=" * 80)

try:

    parse_response(
        raw,
        claims,
        record
    )

    print("PASS: Response is valid.")

except Exception as exc:

    print("Exception type:", type(exc).__name__)

    print("Exception details:", repr(exc))

    traceback.print_exc()


# 7. Save raw response for inspection

output_path = (
    CACHE_PATH.parent
    / "REV0009_failed_response.json"
)

output_path.write_text(
    json.dumps(
        parsed,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\nRaw response saved:", output_path)

print("New API requests: 0")