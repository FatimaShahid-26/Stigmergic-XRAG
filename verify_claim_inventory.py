import hashlib
import json
from pathlib import Path

import pandas as pd


INVENTORY_DIR = Path(
    "../../Stigmergic-XRAG_Reproduction/"
    "results/revised_evaluation/"
    "semantic_evaluation/human_review/"
    "common_claim_inventory_v1"
).resolve()


# 1. Verify required files

required_files = [
    "common_claim_inventory.csv",
    "annotations_R1.csv",
    "annotations_R2.csv",
    "claim_inventory_summary.csv",
    "annotation_guidelines.txt",
    "blinded_review_dataset.jsonl",
    "inventory_manifest.json",
    "README.txt",
]

print("\nFILE VERIFICATION")
print("=" * 80)

for filename in required_files:

    path = INVENTORY_DIR / filename

    assert path.is_file(), f"Missing: {filename}"

    assert path.stat().st_size > 0

    print(f"PASS: {filename}")


# 2. Load inventory and reviewer templates

inventory = pd.read_csv(
    INVENTORY_DIR / "common_claim_inventory.csv",
    keep_default_na=False
)

reviewer_1 = pd.read_csv(
    INVENTORY_DIR / "annotations_R1.csv",
    keep_default_na=False
)

reviewer_2 = pd.read_csv(
    INVENTORY_DIR / "annotations_R2.csv",
    keep_default_na=False
)

print("\nINVENTORY STRUCTURE")
print("=" * 80)

print("Inventory shape:", inventory.shape)

print("Columns:", inventory.columns.tolist())

print("Reviewer 1 shape:", reviewer_1.shape)

print("Reviewer 2 shape:", reviewer_2.shape)


# 3. Verify claim coverage

assert len(inventory) == 2928

assert inventory["review_id"].nunique() == 180

assert not inventory.duplicated(
    ["review_id", "claim_id"]
).any()

assert inventory["claim_text"].str.strip().ne("").all()

print("\nPASS: Claim coverage and uniqueness.")


# 4. Verify reviewer alignment

common_columns = [
    "review_id",
    "claim_id",
    "claim_text"
]

pd.testing.assert_frame_equal(
    inventory[common_columns],
    reviewer_1[common_columns]
)

pd.testing.assert_frame_equal(
    inventory[common_columns],
    reviewer_2[common_columns]
)

assert reviewer_1["assessment"].eq("").all()

assert reviewer_2["assessment"].eq("").all()

print("PASS: Reviewer inventories aligned.")

print("PASS: All assessment fields are blank.")


# 5. Verify frozen dataset fingerprint

dataset_path = (
    INVENTORY_DIR / "blinded_review_dataset.jsonl"
)

expected_hash = (
    "c3c8723484923a90c5441f92e6779444"
    "e53ec79c84db41733785736304d916e4"
)

observed_hash = hashlib.sha256(
    dataset_path.read_bytes()
).hexdigest()

assert observed_hash == expected_hash

records = [
    json.loads(line)
    for line in dataset_path.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

assert len(records) == 180

assert {
    row["review_id"]
    for row in records
} == set(inventory["review_id"])

print("PASS: Frozen dataset fingerprint verified.")

print("PASS: All source responses represented.")


# 6. Verify blinding

forbidden_columns = {
    "method",
    "query_id",
    "actual_label",
    "prediction_correct",
    "cache_key",
}

for frame in [
    inventory,
    reviewer_1,
    reviewer_2
]:

    assert not (
        forbidden_columns & set(frame.columns)
    )

print("PASS: Private experimental fields excluded.")


# 7. Inventory statistics

print("\nCLAIM CATEGORY DISTRIBUTION")
print("=" * 80)

print(
    inventory["claim_category"].value_counts()
)

counts = inventory.groupby(
    "review_id"
).size()

print("\nCLAIMS PER RESPONSE")
print("=" * 80)

print(counts.describe())

print("\nTotal claims:", len(inventory))

print("Total responses:", len(records))

print("New API calls: 0")

print("\nPASS: Claim inventory structurally verified.")