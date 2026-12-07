import hashlib
import json
import re

from pathlib import Path

import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

SEED = 42
SAMPLE_SIZE = 18

INVENTORY_DIR = Path(
    "../../Stigmergic-XRAG_Reproduction/"
    "results/revised_evaluation/"
    "semantic_evaluation/human_review/"
    "common_claim_inventory_v1"
).resolve()

OUTPUT_DIR = (
    INVENTORY_DIR.parent
    / "inventory_quality_audit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_DATASET_HASH = (
    "c3c8723484923a90c5441f92e6779444"
    "e53ec79c84db41733785736304d916e4"
)


# ============================================================
# 2. Load and verify inputs
# ============================================================

inventory_path = (
    INVENTORY_DIR
    / "common_claim_inventory.csv"
)

dataset_path = (
    INVENTORY_DIR
    / "blinded_review_dataset.jsonl"
)

inventory = pd.read_csv(
    inventory_path,
    keep_default_na=False,
    dtype=str
)

records = [
    json.loads(line)
    for line in dataset_path.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

assert len(inventory) == 2928
assert len(records) == 180

assert not inventory.duplicated(
    ["review_id", "claim_id"]
).any()

dataset_hash = hashlib.sha256(
    dataset_path.read_bytes()
).hexdigest()

assert dataset_hash == EXPECTED_DATASET_HASH

lookup = {
    record["review_id"]: record
    for record in records
}

assert set(lookup) == set(
    inventory["review_id"]
)


# ============================================================
# 3. Define screening patterns
# ============================================================

QUALIFIER_PATTERN = re.compile(
    r"\b(may|might|could|possibly|potentially|"
    r"likely|appears?|suggests?|approximately|"
    r"recorded|documented|unknown|incomplete)\b",
    re.IGNORECASE
)

BUSINESS_PATTERN = re.compile(
    r"\b(traction|profitability|burn rate|"
    r"financial runway|product.market fit|"
    r"operational progress|capital efficiency|"
    r"revenue|business network)\b",
    re.IGNORECASE
)

CONJUNCTION_PATTERN = re.compile(
    r"\b(and|or|whereas|while|but)\b",
    re.IGNORECASE
)

PEER_PATTERN = re.compile(
    r"\bE\d{2}\b"
)

NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z])\d+(?:[.,]\d+)*"
)


def normalize(text):

    text = text.casefold()

    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    return " ".join(text.split())


# ============================================================
# 4. Screen individual claims
# ============================================================

audit = inventory.copy()

audit["normalized_claim"] = (
    audit["claim_text"].map(normalize)
)

audit["duplicate_candidate"] = (
    audit.duplicated(
        ["review_id", "normalized_claim"],
        keep=False
    )
)

audit["conjunction_present"] = (
    audit["claim_text"].map(
        lambda x: bool(
            CONJUNCTION_PATTERN.search(x)
        )
    )
)

audit["disjunction_present"] = (
    audit["claim_text"].str.contains(
        r"\bor\b",
        case=False,
        regex=True
    )
)

audit["business_attribute_present"] = (
    audit["claim_text"].map(
        lambda x: bool(
            BUSINESS_PATTERN.search(x)
        )
    )
)

audit["peer_count"] = (
    audit["claim_text"].map(
        lambda x: len(
            set(PEER_PATTERN.findall(x))
        )
    )
)

audit["multiple_peers"] = (
    audit["peer_count"] > 1
)

audit["qualifier_candidate"] = [
    bool(
        QUALIFIER_PATTERN.search(
            row.source_response_text
        )
    )
    and not bool(
        QUALIFIER_PATTERN.search(
            row.claim_text
        )
    )
    for row in audit.itertuples()
]

audit["source_disjunction_candidate"] = [
    bool(
        re.search(
            r"\bor\b",
            row.source_response_text,
            re.IGNORECASE
        )
    )
    and not bool(
        re.search(
            r"\bor\b",
            row.claim_text,
            re.IGNORECASE
        )
    )
    for row in audit.itertuples()
]


# ============================================================
# 5. Assign screening priority
# ============================================================

FLAG_COLUMNS = [
    "duplicate_candidate",
    "conjunction_present",
    "disjunction_present",
    "business_attribute_present",
    "multiple_peers",
    "qualifier_candidate",
    "source_disjunction_candidate"
]

audit["flag_count"] = (
    audit[FLAG_COLUMNS]
    .astype(int)
    .sum(axis=1)
)

audit["screening_priority"] = (
    audit["flag_count"].map(
        lambda x:
            "HIGH" if x >= 3
            else "MEDIUM" if x >= 1
            else "LOW"
    )
)

audit.to_csv(
    OUTPUT_DIR / "claim_quality_screening.csv",
    index=False
)


# ============================================================
# 6. Response-level audit
# ============================================================

response_summary = (
    audit.groupby("review_id")
    .agg(
        total_claims=("claim_id", "size"),

        flagged_claims=(
            "flag_count",
            lambda x: int((x > 0).sum())
        ),

        high_priority_claims=(
            "screening_priority",
            lambda x: int((x == "HIGH").sum())
        ),

        total_flags=("flag_count", "sum")
    )
    .reset_index()
)

response_summary["flagged_fraction"] = (
    response_summary["flagged_claims"]
    / response_summary["total_claims"]
)

response_summary.to_csv(
    OUTPUT_DIR / "response_quality_summary.csv",
    index=False
)


# ============================================================
# 7. Select independent audit sample
# ============================================================

PILOT_IDS = {
    "REV0136",
    "REV0111",
    "REV0118",
    "REV0028",
    "REV0009",
    "REV0020"
}

eligible = response_summary.loc[
    ~response_summary["review_id"].isin(
        PILOT_IDS
    )
].sort_values("review_id")

sample = eligible.sample(
    n=SAMPLE_SIZE,
    random_state=SEED
).sort_values("review_id")

sample_ids = sample["review_id"].tolist()

sample_claims = audit.loc[
    audit["review_id"].isin(sample_ids)
].copy()

sample_claims["review_decision"] = ""
sample_claims["corrected_claim_text"] = ""
sample_claims["review_notes"] = ""

sample_claims.to_csv(
    OUTPUT_DIR / "sample_claim_review.csv",
    index=False
)

sample.to_csv(
    OUTPUT_DIR / "sample_selection.csv",
    index=False
)

with (
    OUTPUT_DIR / "sample_source_responses.jsonl"
).open(
    "w",
    encoding="utf-8"
) as file:

    for review_id in sample_ids:

        file.write(
            json.dumps(
                lookup[review_id],
                ensure_ascii=False
            ) + "\n"
        )


# ============================================================
# 8. Preserve previously identified difficult cases
# ============================================================

audit.loc[
    audit["review_id"].isin(PILOT_IDS)
].to_csv(
    OUTPUT_DIR / "previous_pilot_claims.csv",
    index=False
)


# ============================================================
# 9. Save audit manifest
# ============================================================

report = {
    "dataset_sha256": dataset_hash,

    "inventory_sha256": hashlib.sha256(
        inventory_path.read_bytes()
    ).hexdigest(),

    "total_responses": len(records),

    "total_claims": len(inventory),

    "screening_flag_counts": {
        column: int(audit[column].sum())
        for column in FLAG_COLUMNS
    },

    "priority_distribution": {
        str(k): int(v)
        for k, v in audit[
            "screening_priority"
        ].value_counts().items()
    },

    "sample_seed": SEED,

    "sample_response_count": len(sample),

    "sample_claim_count": len(sample_claims),

    "sample_review_ids": sample_ids,

    "previous_pilot_ids": sorted(PILOT_IDS),

    "inventory_modified": False,

    "semantic_validation_completed": False,

    "new_api_requests": 0
}

(
    OUTPUT_DIR / "inventory_audit_manifest.json"
).write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)


# ============================================================
# 10. Display results
# ============================================================

print("\nCLAIM INVENTORY QUALITY AUDIT")
print("=" * 80)

print("Total responses:", len(records))
print("Total claims:", len(inventory))

print("\nSCREENING FLAGS")
print("=" * 80)

for column in FLAG_COLUMNS:

    print(
        f"{column}:",
        int(audit[column].sum())
    )

print("\nSCREENING PRIORITY")
print("=" * 80)

print(
    audit["screening_priority"]
    .value_counts()
    .to_string()
)

print("\nSAMPLE SELECTION")
print("=" * 80)

print(sample.to_string(index=False))

print("\nSample responses:", len(sample))
print("Sample claims:", len(sample_claims))

print("Previous pilot responses:", len(PILOT_IDS))

print("Original inventory modified: NO")
print("New API requests: 0")
print("Output directory:", OUTPUT_DIR)

print("\nPASS: Inventory quality screening completed.")
print("Semantic sample review pending.")