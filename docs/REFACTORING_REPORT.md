# Refactoring and reproducibility report

**Scope:** supplied `01_Dataset_Audit (1).ipynb` (352 total cells), through manual Cell 318 / zero-based index 350. The unexecuted proposed explanation assessment was not added or represented as completed.

## Design decisions

- The source of truth is the uploaded notebook and the existing saved Google Drive project. Keep all original numerical methodology, exact system prompt, random seeds, feature order, ACO fitness components, model, temperature, token limits, and 58-company evaluation population.
- Use a short notebook and a Python CLI. Stage code is separated by research task, and the orchestration explicitly initializes all shared dependencies. No notebook source scraping or execution-count assumptions at runtime. Historical scripts retain a shared state to preserve numerical behavior; a future fully typed/stateless implementation would require more extensive equivalence tests.
- Default to cache-first reporting, not rerunning 54 ML models, thousands of ACO searches or 348 LLM calls. Original input artifacts are read-only; outputs and resumable cache copies go to a different workspace. Input paths, hashes and actual package versions are recorded.
- Preserve the original ACO implementation and reconstructed development ACO separately. Preserve all completed optimizer, weight, relevance and retrieval sensitivity configurations (including negative results). Keep local search as a diagnostic, not part of frozen revised R1_P1.
- Centralize repeated development algorithm definitions. Remove duplicated notebook recovery, repeated smoke tests, obsolete migration/runner execution, hardcoded request budgets and earlier live API calls from the default workflow. The resilient runner is opt-in, with bounded retry behavior preserved.
- The old optimization-progress plot contained three hardcoded displayed screening results. It now derives them from the rerun A0, A3 and AB9 summary tables rather than hardcoding the historical values; this is a reporting-only correction. The frozen selected tuned configuration is unchanged.
- Use strict manifest checks and temporal membership validation. Original v2 cache replay checks all 475 successful keys; revised replay checks cache keys, response parsing, 348 unique planned requests and original paired labels. A changed prompt or context is rejected rather than silently combining predictions from different requests.
- Convert citation lists from validated JSON records, rather than treating CSV citation-list strings as lists. Preserve the original parser, evidence serialization and inference settings. No new numerical or semantic faithfulness claims.
- Copy the notebook's displayed tables and figures into `reference_results`. They may be rounded or only display selected columns; they are not substitutes for full result CSVs and are not automatically used as model predictions.

## Work packages preserved

| Work package | Code |
|---|---|
| Primary dataset audit and provisional cohort | `data_audit.py` |
| Final temporal cohort and feature engineering | `features.py` |
| Splits / train-only preprocessing / 54 ML baselines | `preprocess.py`, `baselines.py` |
| Original Euclidean retrieval, ACO and objective ablations | `original_retrieval.py`, `original_aco.py` |
| Original prompt, parser and v2 hashes | `evidence_serialization.py`, `original_contexts.py`, `original_cache_verification.py` |
| Initial paired analysis and root-cause diagnostics | `interim_statistics.py`, `original_diagnostics.py` |
| Chronological development population | `development_population.py` |
| Reconstructed ACO, Greedy, random search, local search | `development_algorithms.py` |
| Search budget, alpha/beta, evaporation and elites | `search_budget.py`, `alpha_beta.py`, `boundary_evaporation.py` |
| Held-out development search verification | `optimizer_verification.py` |
| Objective weights, predictive relevance and retrieval | `fitness_sensitivity.py`, `predictive_relevance.py`, `predictive_retrieval.py` |
| Revised evaluation configuration and historical pool | `freeze_architecture.py`, `expanded_population.py` |
| Revised retrieval/selection and context integrity | `revised_context_generation.py`, `context_integrity.py`, `context_audit.py` |
| Revised request manifest and resumable inference | `revised_messages.py`, `inference_engine.py`, `completion_audit.py` |
| Final 522-response, 19-method predictive comparison | `final_metrics.py`, `evaluation_function.py` |
| Bootstrap, McNemar and variability | `statistics.py`, `variability.py` |

All file names above are under `src/stigmergic_xrag/stages/`. `docs/cell_mapping.csv` identifies original zero-based cell index, execution count, destination and disposition. Multiple mappings are deliberate where code is used in more than one phase. The notebook contains 352 total cells, not 317 actual saved cells; manual labels are a different numbering convention. The earlier dataset-selection code is archived as non-executable text. The original `.ipynb` remains the authoritative record of removed historical execution scaffolding and every prior display. Live original LLM pilot and legacy migration are not automatically reproducible in a new empty project through the short notebook; the validated v2 cache is required for the frozen paired study.

## QA boundaries

Static compilation and offline synthetic tests are local verification of software behavior. They do not establish numerical equivalence of the real-data experiments. The complete original CSVs, original Google Drive caches and Gemini service were not available for execution here. Real-data reproduction requires the user's original project directory. The original recorded dependency versions were captured when present; later environment/library changes may alter floating-point values, ranks or optimizer selections. The source hash checks deliberately stop when that happens. The cache-first report path was exercised with dimension-matched synthetic artifacts; the raw dataset rebuild, full development run, revised context rebuild on real data and live inference have not been executed locally.

## Scientific status unchanged

The revised ACO scored 0.4987 Macro-F1, original ACO 0.4963, expanded original ACO 0.5469, expanded weighted LR 0.6037. None of the 13 tested paired Macro-F1 intervals excludes zero, and none of the 13 Holm-adjusted McNemar tests is significant. Identical serialized prompts gave 16 agreements and 2 disagreements across 18 pairwise comparisons. These figures are reference results from the uploaded notebook, not new measurements from this refactor. No claim of equal models follows from nonsignificance. Explainability validation, source provenance and licensing, stricter reporting-time sensitivity, independent validation, and independent novelty verification remain pending. The proposed explanation-evaluation cells beyond Cell 318 were not executed in the supplied notebook and are not part of the completed pipeline.
