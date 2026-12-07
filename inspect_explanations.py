from pathlib import Path
import pandas as pd
import json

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

print("=" * 80)
print("EXPLANATION DATA INSPECTION")
print("=" * 80)

# 1. Load final paired predictions

predictions = pd.read_csv(
    RESULTS_DIR / "final_paired_predictions.csv"
)

print("\nPrediction dataset shape:")
print(predictions.shape)

print("\nAvailable columns:")
for column in predictions.columns:
    print(f"  - {column}")

print("\nPredictions per method:")
print(predictions.groupby("method").size())

# 2. Verify explanation fields

required_fields = [
    "query_id",
    "method",
    "prediction",
    "actual_label",
    "explanation",
    "cited_evidence",
    "limitations"
]

print("\nRequired explanation fields:")

missing_fields = []

for field in required_fields:

    if field in predictions.columns:

        missing_values = predictions[field].isna().sum()

        print(
            f"[PASS] {field}: "
            f"{missing_values} missing values"
        )

    else:
        print(f"[FAIL] {field}")
        missing_fields.append(field)

assert not missing_fields, missing_fields

# 3. Validate paired evaluation structure

assert len(predictions) == 522

assert predictions["query_id"].nunique() == 58

assert predictions["method"].nunique() == 9

assert not predictions.duplicated(
    ["query_id", "method"]
).any()

assert predictions.groupby(
    "method"
).size().eq(58).all()

print("\nPASS: Paired evaluation structure verified.")

# 4. Inspect a sample explanation

sample = predictions[
    predictions["method"] == "Revised_ACO"
].iloc[0]

print("\nSAMPLE REVISED ACO RESPONSE")
print("-" * 80)

for field in required_fields:

    print(f"\n{field}:")
    print(sample[field])

print("\nCitation representation:")
print(type(sample["cited_evidence"]).__name__)

# 5. Inspect original and revised contexts

original_contexts = pd.read_csv(
    SOURCE_DIR
    / "results"
    / "optimization"
    / "selected_contexts.csv"
)

revised_contexts = pd.read_csv(
    RESULTS_DIR
    / "revised_selected_contexts.csv"
)

print("\nORIGINAL CONTEXTS")
print("Shape:", original_contexts.shape)
print("Columns:", original_contexts.columns.tolist())

print("\nREVISED CONTEXTS")
print("Shape:", revised_contexts.shape)
print("Columns:", revised_contexts.columns.tolist())

# 6. Inspect reconstructed request manifest

manifest_path = (
    RESULTS_DIR
    / "revised_request_manifest.jsonl"
)

with manifest_path.open(
    "r", encoding="utf-8"
) as file:

    manifest = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

print("\nREVISED REQUEST MANIFEST")
print("Records:", len(manifest))

assert len(manifest) == 348

print("Available keys:")
print(list(manifest[0].keys()))

# 7. Inspect identical-prompt comparisons

identical_prompts = pd.read_csv(
    RESULTS_DIR / "identical_prompt_variability.csv"
)

print("\nIDENTICAL-PROMPT COMPARISONS")
print("Shape:", identical_prompts.shape)
print("Columns:", identical_prompts.columns.tolist())

assert len(identical_prompts) == 18

print("\n" + "=" * 80)
print("PASS: Explanation data inspection completed.")
print("=" * 80)