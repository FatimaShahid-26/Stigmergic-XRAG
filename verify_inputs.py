from pathlib import Path

SOURCE_DIR = Path("../../Stigmergic-XRAG").resolve()

REQUIRED_FILES = [
    "data/processed/primary_2013/original_features_raw.csv",
    "data/processed/primary_2013/feature_quality_indicators.csv",

    "results/baselines/all_baseline_predictions.csv",

    "results/retrieval/top50_candidates.csv",

    "results/optimization/optimization_results.csv",
    "results/optimization/selected_contexts.csv",

    "results/llm/llm_response_cache_v2.jsonl",
    "results/llm/interim_evaluation/interim_query_ids.json",
    "results/llm/interim_evaluation/interim_paired_predictions.csv",

    "results/revised_evaluation/revised_selected_contexts.csv",
    "results/revised_evaluation/revised_candidates.csv",
    "results/revised_evaluation/revised_optimization_results.csv",
    "results/revised_evaluation/revised_llm_response_cache_v2.jsonl"
]

print("Source directory:", SOURCE_DIR)
print("=" * 80)

missing = []

for relative_path in REQUIRED_FILES:

    path = SOURCE_DIR / relative_path

    if path.is_file() and path.stat().st_size > 0:

        size_kb = path.stat().st_size / 1024

        print(
            f"[PASS] {relative_path} "
            f"({size_kb:.2f} KB)"
        )

    else:

        print(f"[FAIL] {relative_path}")
        missing.append(relative_path)

print("=" * 80)

print("Required files:", len(REQUIRED_FILES))
print("Available files:", len(REQUIRED_FILES) - len(missing))
print("Missing or empty files:", len(missing))

if missing:
    raise SystemExit("FAIL: Required inputs are missing.")

print("\nPASS: All required research artifacts are available.")