# Stigmergic-XRAG — Reproducible research pipeline

**Frozen exploratory research version | 4 December 2026 | Original manual Cell 318 / uploaded notebook index 350**

This package restructures the supplied 352-cell Colab notebook into a 28-cell entrypoint, modular Python stage scripts, a cache-first runner, a frozen research configuration, reference tables/figures, a cell-to-module map and offline tests. It does not claim improved accuracy or a new research contribution. The original notebook remains the chronological archive of failed attempts, earlier dataset alternatives and API execution history.

## Quick start (recommended: Google Colab)

1. Upload `Stigmergic_XRAG_Clean_Pipeline.ipynb` to Colab (File > Upload notebook).
2. Upload `Stigmergic_XRAG_Pipeline.zip` to the Colab Files panel (`/content`), or save the ZIP directly in your Google Drive's My Drive root.
3. Run the notebook's cells in order. Mount Google Drive when requested. Default input: `/content/drive/MyDrive/Stigmergic-XRAG`. Default output: `/content/drive/MyDrive/Stigmergic-XRAG_Reproduction`.
4. Leave all optional rebuild flags `False` and the API attempt budget `0` for the first run. The notebook should recover the completed 348 revised predictions, validate the original 475 successful cache entries, reuse the 174 original comparator predictions and regenerate the final paired results. No new API requests are necessary when the saved cache is complete.
5. Check `results/revised_evaluation/reported_result_reconciliation.csv` in the reproduction workspace. It compares selected regenerated metrics with the original notebook's reported rounded values. A mismatch must be investigated, not hidden. The original project is not overwritten.

The source ZIP contains code, not the full Crunchbase data, private LLM responses or Google Drive caches. It requires the original saved research directory. If only the notebook is available, browse the **reference_results/** folder for the exported displayed tables and figures. These are historical reference outputs, not newly reproduced experimental data.

## What is inside?

```
Stigmergic_XRAG_Pipeline/
  Stigmergic_XRAG_Clean_Pipeline.ipynb   # Short Colab entrypoint
  main.py                              # CLI entrypoint
  requirements.txt                     # Recorded versions where available
  requirements-colab.txt               # Existing Colab environment guidance
  configs/
    research.json                      # Frozen configuration and reconciliation targets
    system_prompt.txt                   # Exact original system prompt
  src/stigmergic_xrag/
    pipeline.py                        # Orchestration, source loading, validation and safe cache reuse
    stages/                            # Named research stages and original algorithms
  reference_results/                   # Extracted displayed tables and figures
  docs/
    cell_mapping.csv                   # Zero-based notebook index -> module
    REFACTORING_REPORT.md                # Decisions, scope, limitations and QA
    early_dataset_exploration.py.txt    # Non-executable earlier dataset exploration archive
    TEST_RESULTS.txt                    # Local synthetic/static QA record
  tests/test_pipeline.py                # Offline unit and integration tests
```

The package is a **stage-based reproducibility refactor**. A shared, explicitly owned experiment namespace preserves the original notebook's globals and function semantics across related stages, especially the changing ACO objective weights. The pipeline does not execute an `.ipynb` file or recover notebook definitions at runtime. Some historical scripts still contain stage-local loops, mutable state and plotting logic to avoid silently changing the experiments. It is not a fully stateless object-oriented rewrite of every original function.

## Run modes

All modes use a separate `--output` directory. Use different output directories for independent experiments. Reuse the same output workspace only when resuming the same frozen request manifest. Avoid simultaneous notebook/CLI writes to one cache.

| Mode | Behavior | Live API |
|---|---|---|
| `report` (default) | Validate original/saved revised artifacts, reuse responses, regenerate final results and paired statistics | No |
| `prepare` | Validate original cache and reconstruct revised request manifest; stop before evaluation | No |
| `rebuild-contexts` | Refit expanded preprocessing and feature weights, rerun revised retrieval and six selectors; compare ordered context selections and request hashes before reusing saved responses | No |
| `resume` | Prepare, recover completed predictions and optionally execute missing revised requests with explicit attempt budget; evaluate only when complete | Only positive `--api-budget` |
| `interim` | Recreate original 58-company paired interim evaluation, citation screening, blinded review export and diagnostics | No |
| `development` | Rebuild expanded chronological folds, search-budget and alpha/beta/evaporation screening, local search, fitness, predictive relevance and retrieval comparisons | No |
| `original` | Rebuild the original offline preprocessing, 54 ML baselines, Top-50 retrieval, seven context selectors and objective ablations from saved feature CSVs | No |
| `raw` | As `original` but first rerun the primary relational dataset audit and final feature generation from seven raw CSVs | No |

The original pilot/60-company LLM execution and legacy cache migration are historical and intentionally **not automatically rerun**. The source v2 cache and fixed 58-company paired cohort are the basis of this report. Live resume concerns only the six revised methods (348 requests). A fresh, independent end-to-end benchmark would require a separately versioned cohort and inference plan, not silent reuse of this exploratory cache.

### CLI examples (Linux / Colab shell)

Extract the ZIP, enter the folder and install dependencies in an isolated environment if required. The originally recorded environment was Python 3.13.18, pandas 2.2.3, NumPy 2.4.6, scikit-learn 1.6.1, XGBoost 3.4.1. Other dependency versions were not recorded. `requirements.txt` preserves the reported versions where available; not all combinations are guaranteed to resolve on all Python versions. On Colab, first use the existing runtime and install only missing libraries; record actual versions and check reconciliation.

```bash
python main.py --source /content/drive/MyDrive/Stigmergic-XRAG \
  --output /content/drive/MyDrive/Stigmergic-XRAG_Reproduction --mode report
```

Rebuild only revised contexts (separate output):

```bash
python main.py --source /content/drive/MyDrive/Stigmergic-XRAG \
  --output /content/drive/MyDrive/Stigmergic-XRAG_ContextRebuild --mode rebuild-contexts
```

Resume an incomplete revised cache only if there is verified quota. The key is read privately at runtime or from `GEMINI_API_KEY` (environment variable). The API budget counts attempts, including retries. Zero is always offline.

```bash
python main.py --source /content/drive/MyDrive/Stigmergic-XRAG \
  --output /content/drive/MyDrive/Stigmergic-XRAG_Reproduction --mode resume --api-budget 20
```

### Required inputs for default report mode

Relative to the source project:

```
data/processed/primary_2013/original_features_raw.csv
data/processed/primary_2013/feature_quality_indicators.csv
results/baselines/all_baseline_predictions.csv
results/retrieval/top50_candidates.csv
results/optimization/optimization_results.csv
results/optimization/selected_contexts.csv
results/llm/llm_response_cache_v2.jsonl
results/llm/interim_evaluation/interim_query_ids.json
results/llm/interim_evaluation/interim_paired_predictions.csv
results/revised_evaluation/revised_selected_contexts.csv
results/revised_evaluation/revised_candidates.csv
results/revised_evaluation/revised_optimization_results.csv
results/revised_evaluation/revised_llm_response_cache_v2.jsonl
```

The revised request manifest `results/revised_evaluation/revised_request_manifest.jsonl` is additionally checked when present. The revised cache can be absent/partial in `prepare` or `resume` mode; default full evaluation requires 348 validated successes. `original` mode also requires `funding_features_raw.csv`. `raw` mode requires the seven CSVs under `data/raw/crunchbase2013_ntds`, as used in the notebook. The source project paths are explicitly documented; no dataset is downloaded automatically.

### Principal regenerated outputs

Under `<output>/results/revised_evaluation/`:

- `revised_selected_contexts.csv`, `revised_candidates.csv`, `revised_context_summary.csv`, `revised_request_manifest.jsonl`, `revised_llm_response_cache_v2.jsonl`
- `original_cache_verification.csv`, `revised_completion_audit.csv`, `final_paired_predictions.csv`, `final_llm_metrics.csv`
- `final_ml_llm_comparison.csv`, `original_vs_revised_aco.csv`, `methodological_contributions.csv`
- `unified_statistical_predictions.csv`, `final_bootstrap_confidence_intervals.csv`, `final_paired_bootstrap.csv`, `final_mcnemar_tests.csv`
- `identical_prompt_variability.csv`, `aco_greedy_context_analysis.csv`, `reported_result_reconciliation.csv`
- four final figures (LLM Macro-F1, contributions, ML versus LLM, confidence intervals)

`<output>/run_manifest.json` records source hashes, package versions, stage statuses and whether live inference was enabled. No API key is written to the manifest. Keep raw response caches and per-company evidence private when sharing a public code repository; check dataset terms before publication.

## Validation and research limitations

The supplied notebook was inspected in full; all packaged stage scripts were compiled. A complete local synthetic test run before final packaging additions exercised the exact prompt fingerprint, ACO scalar/vectorized fitness, deterministic seeded selection, one-swap local search, protected output paths, cache-first reporting using dimension-matched synthetic inputs, and corrupted-cache rejection. A follow-up test run of the final additions was interrupted by the local execution timeout before its completion summary (see `docs/TEST_RESULTS.txt`). These are local software checks, **not numerical reproduction on the actual Crunchbase dataset**. Full Google Drive reproduction, raw ingestion, the lengthy development search and live Gemini calls have not been executed in this environment. Run the default Colab workflow to verify real-data equivalence.

The research target is conditional documented acquisition/IPO versus closure within 36 months, not general startup success. The observed-outcome expanded historical pool is subject to early-outcome selection and reporting-time bias; event-date checks do not establish data availability at historical prediction time. The 58 companies were repeatedly examined, so statistical results are exploratory. The original and reconstructed development ACO engines are preserved separately. No significant predictive advantage was established. Semantic explanation faithfulness, stricter reporting-time sensitivity, provenance/licensing, independent novelty verification and independent validation remain open. This cleanup does not resolve those scientific limitations.

To rerun the offline software tests (synthetic inputs generated in temporary directories):

```bash
python -m unittest discover -s tests -v
```

See `docs/REFACTORING_REPORT.md` and `docs/cell_mapping.csv` for traceability. No new research architecture or explanation score has been introduced.
