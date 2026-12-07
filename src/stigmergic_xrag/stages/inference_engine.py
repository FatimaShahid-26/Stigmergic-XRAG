"""Original v2 caching and bounded resilient inference controller; API calls opt-in only.

Extracted from the supplied notebook; indices below are zero-based.
Run through ResearchPipeline, not as an isolated script.
"""


# Original notebook index 170; execution_count=183
def get_cached_prediction_v2(query_id, method):

    cache_key = get_request_cache_key_v2(
        query_id,
        method
    )

    record = response_cache_v2.get(cache_key)

    if record is None:
        return None

    assert record["query_id"] == query_id
    assert record["method"] == method

    if record.get("status") == "success":
        return record.copy()

    return None

def run_llm_prediction_v2(query_id, method):

    cached = get_cached_prediction_v2(
        query_id,
        method
    )

    if cached is not None:
        return cached

    messages = build_messages(
        query_id,
        method
    )

    cache_key = get_request_cache_key_v2(
        query_id,
        method
    )

    start = time.perf_counter()

    record = {
        "cache_key": cache_key,
        "cache_version": 2,
        "query_id": query_id,
        "method": method,
        "model": LLM_MODEL,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }

    try:

        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS
        )

        choice = response.choices[0]

        record["raw_response"] = (
            choice.message.content
        )

        record["finish_reason"] = (
            choice.finish_reason
        )

        if choice.finish_reason != "stop":

            raise ValueError(
                f"Incomplete response: {choice.finish_reason}"
            )

        parsed = parse_llm_response(
            choice.message.content,
            method
        )

        record.update(parsed)

        usage = response.usage

        record.update({
            "status": "success",
            "input_tokens":
                usage.prompt_tokens if usage else None,
            "output_tokens":
                usage.completion_tokens if usage else None
        })

    except Exception as error:

        record.update({
            "status": "error",
            "error": str(error),
            "error_code": getattr(
                error,
                "status_code",
                None
            )
        })

    record["runtime_seconds"] = (
        time.perf_counter() - start
    )

    with open(
        CACHE_PATH_V2,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )

        file.flush()

    if record["status"] == "success":

        response_cache_v2[cache_key] = record

    return record


# Original notebook index 173; execution_count=186
REQUEST_INTERVAL = 5.0

MAX_ATTEMPTS_PER_REQUEST = 3

RETRY_DELAYS = [15, 45]

def run_resumable_experiment_v2(
    query_ids,
    methods,
    max_new_requests
):

    api_attempts = 0

    stop_reason = "completed"

    last_request_started = None

    pending = [

        (query_id, method)

        for query_id in query_ids

        for method in methods

        if get_cached_prediction_v2(
            query_id,
            method
        ) is None
    ]

    print("Pending requests:", len(pending))

    for query_id, method in tqdm(pending):

        completed = False

        for attempt in range(
            MAX_ATTEMPTS_PER_REQUEST
        ):

            if api_attempts >= max_new_requests:

                stop_reason = "request_budget_reached"

                break

            if last_request_started is not None:

                elapsed = (
                    time.monotonic()
                    - last_request_started
                )

                time.sleep(
                    max(
                        0,
                        REQUEST_INTERVAL - elapsed
                    )
                )

            last_request_started = (
                time.monotonic()
            )

            result = run_llm_prediction_v2(
                query_id,
                method
            )

            api_attempts += 1

            if result["status"] == "success":

                completed = True

                break

            error_code = result.get("error_code")

            print(
                f"\nRequest failed: "
                f"{query_id} | {method} | "
                f"HTTP {error_code}"
            )

            if error_code == 429:

                stop_reason = "rate_or_quota_limit"

                break

            if (
                error_code == 503

                and attempt <
                MAX_ATTEMPTS_PER_REQUEST - 1

                and api_attempts < max_new_requests
            ):

                delay = RETRY_DELAYS[attempt]

                print(
                    f"Retrying after {delay} seconds."
                )

                time.sleep(delay)

            else:

                stop_reason = "inference_error"

                break

        if not completed:

            if stop_reason == "completed":

                stop_reason = "inference_error"

            print("\nStopping safely.")

            break

    # Reconstruct results from the corrected cache,
    # including successful predictions from earlier runs.

    records = []

    for query_id in query_ids:

        for method in methods:

            result = get_cached_prediction_v2(
                query_id,
                method
            )

            if result is not None:

                records.append(result)

    results_df = pd.DataFrame(records)

    summary = {
        "planned_predictions":
            len(query_ids) * len(methods),

        "successful_predictions":
            len(results_df),

        "remaining_predictions":
            len(query_ids) * len(methods)
            - len(results_df),

        "new_api_attempts":
            api_attempts,

        "stop_reason":
            stop_reason
    }

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    return results_df, summary


# Original notebook index 330; execution_count=140
#cell 299

from collections import deque

TRANSIENT_ERROR_CODES = {
    408, 500, 502, 503, 504
}

RESILIENT_RETRY_DELAYS = [15, 45]

MAX_CONSECUTIVE_FAILURES = 5

MAX_REQUEST_ATTEMPTS = 6

print("Transient errors:", TRANSIENT_ERROR_CODES)
print("Retry delays:", RESILIENT_RETRY_DELAYS)
print("Circuit breaker:", MAX_CONSECUTIVE_FAILURES)
print("Maximum attempts per request:", MAX_REQUEST_ATTEMPTS)

print("\nPASS: Resilience configuration initialized.")


# Original notebook index 331; execution_count=141
def run_resilient_experiment(
    query_ids,
    methods,
    max_new_requests
):

    pending = deque(
        (query_id, method)
        for query_id in query_ids
        for method in methods
        if get_cached_prediction_v2(
            query_id, method
        ) is None
    )

    total_pending = len(pending)

    api_attempts = 0
    consecutive_failures = 0
    last_request_started = None

    stop_reason = "completed"

    deferred_requests = []
    exhausted_requests = []

    attempt_counts = {}

    print("Pending predictions:", total_pending)
    print("API attempt budget:", max_new_requests)

    with tqdm(total=total_pending) as progress:

        while pending:

            if api_attempts >= max_new_requests:

                stop_reason = "request_budget_reached"
                break

            query_id, method = pending.popleft()

            key = (query_id, method)

            attempt_counts.setdefault(key, 0)

            if get_cached_prediction_v2(
                query_id, method
            ) is not None:

                progress.update(1)
                continue

            completed = False
            should_stop = False

            for attempt in range(3):

                if api_attempts >= max_new_requests:

                    stop_reason = "request_budget_reached"
                    pending.appendleft(key)
                    should_stop = True
                    break

                if attempt_counts[key] >= MAX_REQUEST_ATTEMPTS:
                    break

                if last_request_started is not None:

                    elapsed = (
                        time.monotonic()
                        - last_request_started
                    )

                    time.sleep(
                        max(
                            0,
                            REQUEST_INTERVAL - elapsed
                        )
                    )

                last_request_started = time.monotonic()

                result = run_llm_prediction_v2(
                    query_id,
                    method
                )

                api_attempts += 1
                attempt_counts[key] += 1

                if result["status"] == "success":

                    consecutive_failures = 0
                    completed = True

                    progress.update(1)

                    break

                error_code = result.get("error_code")

                consecutive_failures += 1

                print(
                    f"\nFailed: {query_id} | "
                    f"{method} | HTTP {error_code}"
                )

                if error_code == 429:

                    stop_reason = "rate_or_quota_limit"
                    pending.appendleft(key)
                    should_stop = True
                    break

                if error_code not in TRANSIENT_ERROR_CODES:

                    stop_reason = "non_transient_error"
                    pending.appendleft(key)
                    should_stop = True
                    break

                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:

                    stop_reason = "service_unavailable"
                    pending.appendleft(key)
                    should_stop = True
                    break

                if (
                    attempt < 2
                    and attempt_counts[key] < MAX_REQUEST_ATTEMPTS
                    and api_attempts < max_new_requests
                ):

                    delay = RESILIENT_RETRY_DELAYS[attempt]

                    print(
                        f"Retrying after {delay} seconds."
                    )

                    time.sleep(delay)

            if should_stop:
                break

            if not completed:

                if attempt_counts[key] < MAX_REQUEST_ATTEMPTS:

                    pending.append(key)

                    deferred_requests.append(key)

                    print(
                        "Request deferred. "
                        "Continuing with next request."
                    )

                else:

                    exhausted_requests.append(key)

                    print(
                        "Request retry limit reached. "
                        "Preserved for a future run."
                    )

            progress.set_postfix({
                "attempts": api_attempts,
                "cached": len(response_cache_v2),
                "deferred": len(deferred_requests)
            })

    records = []

    for query_id in query_ids:

        for method in methods:

            record = get_cached_prediction_v2(
                query_id, method
            )

            if record is not None:
                records.append(record)

    results_df = pd.DataFrame(records)

    planned = len(query_ids) * len(methods)

    if (
        len(results_df) < planned
        and stop_reason == "completed"
    ):

        stop_reason = "unresolved_requests"

    summary = {
        "planned_predictions": planned,
        "successful_predictions": len(results_df),
        "remaining_predictions": planned - len(results_df),
        "new_api_attempts": api_attempts,
        "deferred_requests": len(deferred_requests),
        "exhausted_requests": len(exhausted_requests),
        "stop_reason": stop_reason
    }

    print(json.dumps(summary, indent=4))

    return results_df, summary


print("PASS: Resilient inference controller initialized.")
