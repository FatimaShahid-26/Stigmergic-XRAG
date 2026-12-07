import json

from pathlib import Path

import pandas as pd


SOURCE_DIR = Path(
    "../../Stigmergic-XRAG"
).resolve()

REPRODUCTION_DIR = Path(
    "../../Stigmergic-XRAG_Reproduction"
).resolve()

RESULTS_DIR = (
    REPRODUCTION_DIR
    / "results"
    / "revised_evaluation"
)


def load_jsonl(path):

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


# ============================================================
# 1. Inspect exact revised prompts
# ============================================================

manifest = load_jsonl(
    RESULTS_DIR
    / "revised_request_manifest.jsonl"
)

print("\nREVISED REQUEST MANIFEST")
print("=" * 80)

print("Total records:", len(manifest))

assert len(manifest) == 348

sample = next(
    record
    for record in manifest
    if record["method"] == "Revised_ACO"
)

print("\nQuery ID:", sample["query_id"])

print("Method:", sample["method"])

print("Cache key:", sample["cache_key"])

print("\nSYSTEM PROMPT")
print("-" * 80)

print(
    sample["messages"][0]["content"]
)

payload = json.loads(
    sample["messages"][1]["content"]
)

print("\nUSER PAYLOAD KEYS")
print(list(payload.keys()))

print("\nTARGET STARTUP")
print("-" * 80)

print(
    json.dumps(
        payload["target_startup"],
        indent=4,
        ensure_ascii=False
    )
)

print("\nHISTORICAL PEERS")
print("-" * 80)

print(
    "Total peers:",
    len(payload["historical_peers"])
)

print("\nFirst two historical peers:")

print(
    json.dumps(
        payload["historical_peers"][:2],
        indent=4,
        ensure_ascii=False
    )
)


# ============================================================
# 2. Inspect the matching explanation
# ============================================================

predictions = pd.read_csv(
    RESULTS_DIR
    / "final_paired_predictions.csv"
)

matching = predictions[
    (
        predictions["query_id"]
        == sample["query_id"]
    )
    &
    (
        predictions["method"]
        == sample["method"]
    )
]

assert len(matching) == 1

row = matching.iloc[0]

assert row["cache_key"] == sample["cache_key"]

print("\nMATCHING LLM RESPONSE")
print("=" * 80)

for field in [

    "prediction_text",

    "prediction",

    "explanation",

    "cited_evidence",

    "limitations",

]:

    print(f"\n{field}:")

    print(row[field])


# ============================================================
# 3. Inspect the original inference cache
# ============================================================

original_cache = load_jsonl(

    SOURCE_DIR

    / "results"

    / "llm"

    / "llm_response_cache_v2.jsonl"

)

print("\nORIGINAL INFERENCE CACHE")
print("=" * 80)

print("Total cache records:", len(original_cache))

successful = [

    record

    for record in original_cache

    if record.get("status") == "success"

]

print(
    "Successful records:",
    len(successful)
)

if successful:

    original_sample = successful[0]

    print("\nOriginal cache keys:")

    print(
        list(original_sample.keys())
    )

    print("\nOriginal cache field types:")

    for key, value in original_sample.items():

        print(
            key,
            ":",
            type(value).__name__
        )

    print(

        "\nContains serialized messages:",

        "messages" in original_sample

    )


# ============================================================
# 4. Inspect raw feature schema
# ============================================================

features = pd.read_csv(

    SOURCE_DIR

    / "data"

    / "processed"

    / "primary_2013"

    / "original_features_raw.csv"

)

quality = pd.read_csv(

    SOURCE_DIR

    / "data"

    / "processed"

    / "primary_2013"

    / "feature_quality_indicators.csv"

)

print("\nRAW FEATURE DATA")
print("=" * 80)

print("Shape:", features.shape)

print("Columns:", features.columns.tolist())

print("\nFEATURE QUALITY DATA")

print("Shape:", quality.shape)

print("Columns:", quality.columns.tolist())


# ============================================================
# 5. Verify method coverage
# ============================================================

print("\nINFERENCE SOURCE DISTRIBUTION")
print("=" * 80)

print(
    predictions.groupby(
        ["method", "inference_source"]
    ).size()
)

print("\nMANIFEST COVERAGE")

manifest_keys = {

    (
        record["query_id"],
        record["method"]
    )

    for record in manifest

}

prediction_keys = set(

    zip(

        predictions["query_id"],

        predictions["method"]

    )

)

assert manifest_keys.issubset(
    prediction_keys
)

print(

    "Exact revised prompts available:",

    len(manifest_keys)

)

print(

    "Original prompts requiring recovery:",

    len(prediction_keys - manifest_keys)

)

print("\n" + "=" * 80)

print(
    "PASS: Semantic input inspection completed."
)

print("=" * 80)