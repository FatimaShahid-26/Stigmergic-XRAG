import hashlib
import json

from pathlib import Path

import pandas as pd

from .pipeline import ResearchPipeline, read_jsonl
from .explainability import (
    normalize_citations,
    validate_prediction_structure
)


ORIGINAL_METHOD_MAPPING = {
    "Original_ACO": "ACO",
    "Original_Top10": "Top10",
    "ZeroShot": "ZeroShot",
}


# ============================================================
# 1. Recover experiment state
# ============================================================

def prepare_semantic_state(
    source_dir,
    reproduction_dir
):

    source_dir = Path(source_dir).resolve()
    reproduction_dir = Path(reproduction_dir).resolve()

    if (
        source_dir == reproduction_dir
        or source_dir in reproduction_dir.parents
        or reproduction_dir in source_dir.parents
    ):
        raise ValueError(
            "Source and reproduction directories "
            "must remain separate."
        )

    pipeline = ResearchPipeline(
        source_dir,
        reproduction_dir
    )

    # Offline preparation only.
    pipeline.prepare()

    state = pipeline.state

    required_keys = {

        "build_messages",

        "get_request_cache_key_v2",

        "parse_llm_response",

        "cache_records",

        "response_cache_v2",

        "label_lookup",

        "LLM_MODEL",

        "SYSTEM_PROMPT",

    }

    missing = required_keys - set(state)

    if missing:
        raise RuntimeError(
            f"Missing experiment state: {missing}"
        )

    assert len(
        state["response_cache_v2"]
    ) == 348

    print(
        "\nPASS: Semantic experiment state prepared."
    )

    return pipeline


# ============================================================
# 2. Build successful cache lookup
# ============================================================

def build_cache_lookup(state):

    lookup = {}

    original_successful = [

        record

        for record in state["cache_records"]

        if record.get("status") == "success"

    ]

    assert len(original_successful) == 475

    revised_successful = list(
        state["response_cache_v2"].values()
    )

    assert len(revised_successful) == 348

    for record in (
        original_successful
        + revised_successful
    ):

        cache_key = record["cache_key"]

        assert cache_key not in lookup

        assert record["status"] == "success"

        assert record["finish_reason"] == "stop"

        assert record["cache_version"] == 2

        assert record["model"] == state["LLM_MODEL"]

        lookup[cache_key] = record

    assert len(lookup) == 823

    print(
        "Original successful cache records:",
        len(original_successful)
    )

    print(
        "Revised successful cache records:",
        len(revised_successful)
    )

    print(
        "Total unique successful cache records:",
        len(lookup)
    )

    return lookup


# ============================================================
# 3. Load revised prompt manifest
# ============================================================

def load_revised_manifest(results_dir):

    records = read_jsonl(

        results_dir
        / "revised_request_manifest.jsonl"

    )

    lookup = {}

    assert len(records) == 348

    for record in records:

        key = (
            record["query_id"],
            record["method"]
        )

        assert key not in lookup

        lookup[key] = record

    return lookup


# ============================================================
# 4. Verify prompt and response correspondence
# ============================================================

def recover_semantic_inputs(
    predictions,
    state,
    cache_lookup,
    revised_manifest
):

    semantic_records = []
    audit_records = []

    for row in predictions.itertuples(
        index=False
    ):

        query_id = row.query_id

        evaluation_method = row.method

        inference_method = (
            ORIGINAL_METHOD_MAPPING.get(
                evaluation_method,
                evaluation_method
            )
        )

        is_original = (
            evaluation_method
            in ORIGINAL_METHOD_MAPPING
        )

        # Recover exact original serialization.
        messages = state["build_messages"](
            query_id,
            inference_method
        )

        reconstructed_key = (
            state["get_request_cache_key_v2"](
                query_id,
                inference_method
            )
        )

        # Verify against the final prediction record.
        assert reconstructed_key == row.cache_key, (
            f"Cache key mismatch: "
            f"{query_id}, {evaluation_method}"
        )

        cached = cache_lookup[
            reconstructed_key
        ]

        assert cached["query_id"] == query_id

        assert cached["method"] == inference_method

        assert cached["prediction"] == row.prediction

        assert len(messages) == 2

        assert messages[0]["role"] == "system"

        assert messages[1]["role"] == "user"

        assert (
            messages[0]["content"]
            == state["SYSTEM_PROMPT"]
        )

        # Compare revised requests with saved manifest.
        manifest_verified = None

        if not is_original:

            manifest_record = revised_manifest[
                (query_id, evaluation_method)
            ]

            assert (
                manifest_record["cache_key"]
                == reconstructed_key
            )

            assert (
                manifest_record["messages"]
                == messages
            )

            manifest_verified = True

        # Parse the actual cached model response.
        parsed = state["parse_llm_response"](

            cached["raw_response"],

            inference_method

        )

        assert (
            parsed["prediction"]
            == row.prediction
        )

        assert (
            parsed["prediction_text"]
            == row.prediction_text
        )

        assert (
            parsed["explanation"]
            == row.explanation
        )

        assert (
            parsed["limitations"]
            == row.limitations
        )

        assert (
            parsed["explanation"]
            == cached["explanation"]
        )

        assert (
            parsed["limitations"]
            == cached["limitations"]
        )

        assert (
            parsed["cited_evidence"]
            == cached["cited_evidence"]
        )

        assert (

            normalize_citations(
                parsed["cited_evidence"]
            )

            == normalize_citations(
                row.cited_evidence
            )

        )

        # Verify actual outcome separately.
        actual_label = int(
            state["label_lookup"].loc[query_id]
        )

        assert actual_label == row.actual_label

        # Decode exact evidence supplied to the LLM.
        payload = json.loads(
            messages[1]["content"]
        )

        target = payload["target_startup"]

        peers = payload["historical_peers"]

        expected_peer_count = (

            0 if evaluation_method == "ZeroShot"

            else 10

        )

        assert len(peers) == expected_peer_count

        evidence_ids = [

            peer["evidence_id"]

            for peer in peers

        ]

        assert evidence_ids == [

            f"E{i:02d}"

            for i in range(
                1,
                expected_peer_count + 1
            )

        ]

        # Independent fingerprint for semantic review.
        semantic_message_hash = hashlib.sha256(

            json.dumps(
                messages,
                sort_keys=True,
                ensure_ascii=False
            ).encode("utf-8")

        ).hexdigest()

        semantic_records.append({

            "query_id": query_id,

            "method": evaluation_method,

            "inference_method":
                inference_method,

            "inference_source":
                row.inference_source,

            "cache_key":
                reconstructed_key,

            "semantic_message_sha256":
                semantic_message_hash,

            "model":
                cached["model"],

            "messages":
                messages,

            "target_startup":
                target,

            "historical_peers":
                peers,

            "prediction":
                int(parsed["prediction"]),

            "prediction_text":
                parsed["prediction_text"],

            "actual_label":
                actual_label,

            "explanation":
                parsed["explanation"],

            "cited_evidence":
                parsed["cited_evidence"],

            "limitations":
                parsed["limitations"],

            "raw_response":
                cached["raw_response"],

            "prompt_reconstructed":
                True,

            "cache_hash_verified":
                True,

            "response_verified":
                True,

            "manifest_verified":
                manifest_verified,

        })

        audit_records.append({

            "query_id":
                query_id,

            "method":
                evaluation_method,

            "inference_method":
                inference_method,

            "prompt_source": (

                "reconstructed_original"

                if is_original

                else "verified_revised_manifest"

            ),

            "cache_key":
                reconstructed_key,

            "cache_hash_matches":
                True,

            "response_matches":
                True,

            "manifest_verified":
                manifest_verified,

            "historical_peers":
                len(peers),

            "prediction":
                int(parsed["prediction"]),

            "actual_label":
                actual_label,

        })

    return semantic_records, pd.DataFrame(
        audit_records
    )


# ============================================================
# 5. Validate complete semantic dataset
# ============================================================

def validate_semantic_records(
    records,
    audit
):

    assert len(records) == 522

    assert len(audit) == 522

    assert audit[
        "query_id"
    ].nunique() == 58

    assert audit[
        "method"
    ].nunique() == 9

    assert audit.groupby(
        "method"
    ).size().eq(58).all()

    assert not audit.duplicated(
        ["query_id", "method"]
    ).any()

    assert audit[
        "cache_key"
    ].is_unique

    assert audit[
        "cache_hash_matches"
    ].all()

    assert audit[
        "response_matches"
    ].all()

    original = audit[

        audit["prompt_source"]
        == "reconstructed_original"

    ]

    revised = audit[

        audit["prompt_source"]
        == "verified_revised_manifest"

    ]

    assert len(original) == 174

    assert len(revised) == 348

    assert revised[
        "manifest_verified"
    ].eq(True).all()

    zero_shot = audit[
        audit["method"] == "ZeroShot"
    ]

    rag = audit[
        audit["method"] != "ZeroShot"
    ]

    assert len(zero_shot) == 58

    assert len(rag) == 464

    assert zero_shot[
        "historical_peers"
    ].eq(0).all()

    assert rag[
        "historical_peers"
    ].eq(10).all()

    # All methods must receive the same target
    # features for a given company.
    targets = {}

    for record in records:

        query_id = record["query_id"]

        target = record["target_startup"]

        if query_id in targets:

            assert targets[query_id] == target

        else:

            targets[query_id] = target

    assert len(targets) == 58

    print(
        "\nPASS: Complete semantic dataset verified."
    )


# ============================================================
# 6. Execute semantic input recovery
# ============================================================

def run_semantic_input_recovery(
    source_dir,
    reproduction_dir
):

    pipeline = prepare_semantic_state(
        source_dir,
        reproduction_dir
    )

    state = pipeline.state

    results_dir = (

        Path(reproduction_dir)

        / "results"

        / "revised_evaluation"

    )

    output_dir = (

        results_dir

        / "semantic_evaluation"

    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions = pd.read_csv(

        results_dir

        / "final_paired_predictions.csv"

    )

    validate_prediction_structure(
        predictions
    )

    cache_lookup = build_cache_lookup(
        state
    )

    revised_manifest = load_revised_manifest(
        results_dir
    )

    records, audit = recover_semantic_inputs(

        predictions,

        state,

        cache_lookup,

        revised_manifest

    )

    validate_semantic_records(
        records,
        audit
    )

    # Save verified prompt-response pairs.
    semantic_path = (

        output_dir

        / "verified_semantic_inputs.jsonl"

    )

    with semantic_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(

                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False
                )

                + "\n"

            )

    audit.to_csv(

        output_dir

        / "prompt_recovery_audit.csv",

        index=False

    )

    summary = (

        audit.groupby(
            ["method", "prompt_source"]
        )

        .agg(

            explanations=(
                "query_id", "size"
            ),

            verified_hashes=(
                "cache_hash_matches", "sum"
            ),

            verified_responses=(
                "response_matches", "sum"
            ),

            historical_peers=(
                "historical_peers", "sum"
            ),

        )

        .reset_index()

    )

    summary.to_csv(

        output_dir

        / "prompt_recovery_summary.csv",

        index=False

    )

    print("\nSEMANTIC INPUT RECOVERY SUMMARY")
    print("=" * 80)

    print(
        summary.to_string(index=False)
    )

    print("\nTotal verified prompts:", len(records))

    print(
        "Original reconstructed prompts:",
        int(
            audit["prompt_source"]
            .eq("reconstructed_original")
            .sum()
        )
    )

    print(
        "Revised manifest-verified prompts:",
        int(
            audit["prompt_source"]
            .eq("verified_revised_manifest")
            .sum()
        )
    )

    print(
        "Verified cache hashes:",
        int(
            audit["cache_hash_matches"].sum()
        )
    )

    print(
        "Verified model responses:",
        int(
            audit["response_matches"].sum()
        )
    )

    print(
        "Total supplied historical peers:",
        int(
            audit["historical_peers"].sum()
        )
    )

    print("New API calls: 0")

    print("Output directory:", output_dir)

    print(
        "\nPASS: Semantic input recovery completed."
    )

    return records, audit