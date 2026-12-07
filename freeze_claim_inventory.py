import hashlib
import json
import shutil

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


BASE_DIR = Path(
    "../../Stigmergic-XRAG_Reproduction/"
    "results/revised_evaluation/"
    "semantic_evaluation/human_review"
).resolve()

SOURCE_DIR = (
    BASE_DIR / "common_claim_inventory_v1"
)

AUDIT_DIR = (
    BASE_DIR / "inventory_quality_audit"
)

OUTPUT_DIR = (
    BASE_DIR / "frozen_claim_inventory"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# 1. Verify original inventory

inventory_path = (
    SOURCE_DIR / "common_claim_inventory.csv"
)

inventory = pd.read_csv(
    inventory_path,
    keep_default_na=False,
    dtype=str
)

assert len(inventory) == 2928

assert inventory["review_id"].nunique() == 180

assert not inventory.duplicated(
    ["review_id", "claim_id"]
).any()


# 2. Verify audit provenance

audit_manifest = json.loads(
    (
        AUDIT_DIR / "inventory_audit_manifest.json"
    ).read_text(encoding="utf-8")
)

assert (
    audit_manifest["inventory_sha256"]
    == sha256(inventory_path)
)

dataset_path = (
    SOURCE_DIR / "blinded_review_dataset.jsonl"
)

assert (
    audit_manifest["dataset_sha256"]
    == sha256(dataset_path)
)


# 3. Freeze required input files

files = [
    (
        inventory_path,
        "frozen_claim_inventory.csv"
    ),
    (
        dataset_path,
        "blinded_review_dataset.jsonl"
    ),
    (
        AUDIT_DIR / "claim_quality_screening.csv",
        "claim_quality_screening.csv"
    ),
    (
        AUDIT_DIR / "inventory_audit_manifest.json",
        "inventory_audit_manifest.json"
    )
]

file_hashes = {}

for source, filename in files:

    destination = OUTPUT_DIR / filename

    if destination.exists():

        assert sha256(source) == sha256(destination), (
            f"Frozen file differs: {filename}"
        )

    else:

        shutil.copy2(source, destination)

    assert sha256(source) == sha256(destination)

    file_hashes[filename] = sha256(destination)

    print("PASS:", filename)


# 4. Document methodological decisions

manifest = {
    "inventory_version": "operational_v1",

    "frozen_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "total_responses": 180,

    "total_claims": 2928,

    "primary_evaluator": "gemini-3.1-flash-lite",

    "secondary_evaluator": "gemini-3.8-flash",

    "temperature": 0.0,

    "request_interval_seconds": 15,

    "evaluation_unit": "predefined_claim",

    "request_batching": "one_response_per_request",

    "original_response_context_required": True,

    "inventory_structurally_verified": True,

    "inventory_fully_semantically_validated": False,

    "human_validation_completed": False,

    "automated_segmentation_discontinued": True,

    "segmentation_pilot_versions": 3,

    "segmentation_pilot_responses": 6,

    "additional_sample_responses": 18,

    "additional_sample_claims": 240,

    "original_claim_boundaries_preserved": True,

    "screening_flags_are_confirmed_errors": False,

    "calibration_reference_agreement": 47 / 48,

    "calibration_reference_type": "AI-assisted",

    "evaluation_status": "exploratory",

    "sensitivity_analysis_required": True,

    "known_limitations": [
        "Potential compound claims",
        "Potential semantic redundancy",
        "Potential qualifier loss",
        "Possible omitted assertions",
        "Same-family evaluator bias",
        "Independent human validation pending"
    ],

    "file_sha256": file_hashes,

    "new_api_requests": 0
}

manifest_path = (
    OUTPUT_DIR / "frozen_inventory_manifest.json"
)

if manifest_path.exists():

    previous = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    manifest["frozen_at"] = previous["frozen_at"]

    assert previous == manifest, (
        "Existing frozen manifest differs."
    )

else:

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )


# 5. Display summary

print("\nFROZEN CLAIM INVENTORY")
print("=" * 80)

print("Inventory version: operational_v1")
print("Responses:", 180)
print("Claims:", 2928)
print("Original claims modified: NO")
print("Fully semantically validated: NO")
print("Evaluation status: Exploratory")
print("New API requests: 0")
print("Output directory:", OUTPUT_DIR)

print("\nPASS: Operational claim inventory frozen.")