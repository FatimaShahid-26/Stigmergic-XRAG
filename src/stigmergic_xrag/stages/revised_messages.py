"""Integrate revised contexts, generate 348 manifest entries and audit duplicate prompts.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 320; execution_count=130
assert len(context_lookup) == 2849

expanded_historical_labels = (
    revised_train.set_index(
        "company_id"
    )["label"].to_dict()
)

assert len(expanded_historical_labels) == 630

for (query_id, method), group in (
    revised_selected_contexts.groupby(
        ["query_id", "method"]
    )
):

    group = group.sort_values(
        "context_position"
    )

    context = []

    for position, row in enumerate(
        group.itertuples(index=False),
        start=1
    ):

        candidate_id = row.candidate_id

        assert candidate_id in expanded_historical_labels

        assert (
            expanded_historical_labels[candidate_id]
            == row.candidate_label
        )

        context.append({

            "evidence_id": f"E{position:02d}",

            "features": build_company_evidence(
                candidate_id
            ),

            "historical_outcome": (
                "SUCCESS"
                if expanded_historical_labels[
                    candidate_id
                ] == 1
                else "FAILURE"
            )
        })

    assert len(context) == CONTEXT_K

    assert (
        query_id, method
    ) not in context_lookup

    context_lookup[
        (query_id, method)
    ] = context

assert len(context_lookup) == 2849 + 348

print("Original contexts:", 2849)
print("Revised contexts:", 348)
print("Combined contexts:", len(context_lookup))

print("\nPASS: Revised contexts integrated.")


# Original notebook index 321; execution_count=131
revised_request_records = []

for query_id in REVISED_EVALUATION_IDS:

    for method in NEW_METHODS:

        messages = build_messages(
            query_id,
            method
        )

        assert messages[0]["content"] == SYSTEM_PROMPT

        payload = json.loads(
            messages[1]["content"]
        )

        assert set(payload) == {
            "target_startup",
            "historical_peers"
        }

        assert len(
            payload["historical_peers"]
        ) == CONTEXT_K

        message_hash = hashlib.sha256(
            json.dumps(
                messages,
                sort_keys=True,
                ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()

        revised_request_records.append({

            "query_id": query_id,

            "method": method,

            "cache_key":
                get_request_cache_key_v2(
                    query_id,
                    method
                ),

            "message_hash": message_hash,

            "messages": messages
        })


revised_request_df = pd.DataFrame(
    revised_request_records
)

assert len(revised_request_df) == 348

assert revised_request_df[
    "cache_key"
].is_unique

assert not (
    set(revised_request_df["cache_key"])
    & set(cache_audit_df["cache_key"])
)

duplicate_prompt_groups = (
    revised_request_df.groupby(
        ["query_id", "message_hash"]
    )
    .size()
)

print("Total revised requests:",
      len(revised_request_df))

print(
    "Unique experimental cache keys:",
    revised_request_df["cache_key"].nunique()
)

print(
    "Unique serialized messages:",
    revised_request_df["message_hash"].nunique()
)

print(
    "Identical message groups:",
    (duplicate_prompt_groups > 1).sum()
)

print(
    "Repeated messages within companies:",
    int(
        (duplicate_prompt_groups - 1).sum()
    )
)

revised_request_df.to_json(
    REVISED_DIR / "revised_request_manifest.jsonl",
    orient="records",
    lines=True,
    force_ascii=False
)

print("\nPASS: All revised LLM messages prepared.")
