import json
from pathlib import Path

import numpy as np


SEED = 2026

SEMANTIC_DIR = Path(
    "../../Stigmergic-XRAG_Reproduction"
).resolve() / (
    "results/revised_evaluation/semantic_evaluation"
)

REVIEW_DIR = SEMANTIC_DIR / "human_review"

CALIBRATION_DIR = REVIEW_DIR / "calibration"

CALIBRATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 1. Load verified semantic records
# ============================================================

with (
    SEMANTIC_DIR
    / "verified_semantic_inputs.jsonl"
).open(
    "r",
    encoding="utf-8"
) as file:

    records = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

assert len(records) == 522


# ============================================================
# 2. Exclude final evaluation companies
# ============================================================

manifest = json.loads(

    (
        REVIEW_DIR
        / "private"
        / "review_manifest.json"
    ).read_text(
        encoding="utf-8"
    )

)

evaluation_ids = set(
    manifest["selected_company_ids"]
)

assert len(evaluation_ids) == 20

eligible = [

    record

    for record in records

    if record["query_id"] not in evaluation_ids

]

eligible_ids = sorted({

    record["query_id"]

    for record in eligible

})

assert len(eligible_ids) == 38
assert len(eligible) == 342

print("Eligible calibration companies:", len(eligible_ids))

print("Eligible calibration explanations:", len(eligible))


# ============================================================
# 3. Select six distinct companies
# ============================================================

rng = np.random.default_rng(SEED)

selected_ids = rng.choice(

    eligible_ids,

    size=6,

    replace=False

).tolist()

selected = []

for index, query_id in enumerate(selected_ids):

    candidates = [

        record

        for record in eligible

        if record["query_id"] == query_id

        and (

            record["method"] == "ZeroShot"

            if index == 0

            else record["method"] != "ZeroShot"

        )

    ]

    candidates = sorted(
        candidates,
        key=lambda row: row["method"]
    )

    assert candidates

    position = int(
        rng.integers(len(candidates))
    )

    selected.append(
        candidates[position]
    )

assert len(selected) == 6

assert not (
    set(selected_ids) & evaluation_ids
)


# ============================================================
# 4. Randomize and remove method identities
# ============================================================

order = rng.permutation(len(selected))

calibration_records = []

for index, position in enumerate(order, start=1):

    record = selected[position]

    calibration_records.append({

        "calibration_id":
            f"CAL{index:03d}",

        "target_startup":
            record["target_startup"],

        "historical_peers":
            record["historical_peers"],

        "model_prediction":
            record["prediction_text"],

        "explanation":
            record["explanation"],

        "cited_evidence":
            record["cited_evidence"],

        "limitations":
            record["limitations"],

    })


# ============================================================
# 5. Validate and save
# ============================================================

assert len(calibration_records) == 6

assert sum(

    len(record["historical_peers"]) == 0

    for record in calibration_records

) == 1

assert sum(

    len(record["historical_peers"]) == 10

    for record in calibration_records

) == 5

output_path = (

    CALIBRATION_DIR

    / "calibration_dataset.json"

)

serialized = json.dumps(

    calibration_records,

    indent=2,

    ensure_ascii=False,

    allow_nan=False

)

if output_path.exists():

    assert json.loads(

        output_path.read_text(
            encoding="utf-8"
        )

    ) == calibration_records, (
        "Existing calibration dataset differs."
    )

else:

    output_path.write_text(

        serialized,

        encoding="utf-8"

    )

print("\nCALIBRATION DATASET")
print("=" * 80)

print("Calibration companies:", len(selected_ids))

print("Calibration explanations:", len(calibration_records))

print("Zero-shot explanations: 1")

print("RAG explanations: 5")

print("Overlap with final review companies: 0")

print("New API calls: 0")

print("Output:", output_path)

print("\nPASS: Calibration dataset generated.")