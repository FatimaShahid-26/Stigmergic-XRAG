"""Validate exact original prompts, parser and successful cache records.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 319; execution_count=129
cache_verification_records = []

for record in cache_records:

    if record.get("status") != "success":
        continue

    query_id = record["query_id"]
    method = record["method"]

    expected_key = get_request_cache_key_v2(
        query_id,
        method
    )

    parsed = parse_llm_response(
        record["raw_response"],
        method
    )

    cache_verification_records.append({

        "query_id": query_id,

        "method": method,

        "cache_key": record["cache_key"],

        "hash_matches": (
            record["cache_key"] == expected_key
        ),

        "prediction_matches": (
            parsed["prediction"]
            == record["prediction"]
        ),

        "complete_response": (
            record.get("finish_reason") == "stop"
        )
    })

cache_verification_df = pd.DataFrame(
    cache_verification_records
)

print(
    "Successful cached records:",
    len(cache_verification_df)
)

print(
    "Matching cache keys:",
    cache_verification_df["hash_matches"].sum()
)

print(
    "Matching predictions:",
    cache_verification_df["prediction_matches"].sum()
)

print(
    "Complete responses:",
    cache_verification_df["complete_response"].sum()
)

print(
    "Duplicate successful keys:",
    cache_verification_df["cache_key"]
    .duplicated().sum()
)

cache_verification_df.to_csv(
    REVISED_DIR /
    "original_cache_verification.csv",
    index=False
)

assert len(cache_verification_df) == 475

assert cache_verification_df[
    "hash_matches"
].all()

assert cache_verification_df[
    "prediction_matches"
].all()

assert cache_verification_df[
    "complete_response"
].all()

assert not cache_verification_df[
    "cache_key"
].duplicated().any()

print("\nPASS: Original inference configuration verified.")
