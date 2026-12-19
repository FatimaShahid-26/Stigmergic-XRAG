# Stigmergic-XRAG

**A Temporally Constrained Swarm Intelligence Framework for Explainable Retrieval-Augmented Startup Outcome Prediction**

Semester VII DevOps and reproducible research capstone.

[Repository](https://github.com/FatimaShahid-26/Stigmergic-XRAG) · [GitHub Actions](https://github.com/FatimaShahid-26/Stigmergic-XRAG/actions) · [Public demonstration](https://32.236.227.112/) · [Research manuscript and LaTeX source](paper/)

> **Public demonstration uses synthetic data only.** The public website demonstrates the software workflow, not the original experimental outcomes. Use disposable demonstration credentials and do not enter confidential company information. The historical research deployment is separately hosted, accessible through an authorized SSH tunnel, and is not exposed by the public proxy. The EC2 public IP and its certificate can change or expire; availability is subject to the cloud instance remaining online.

## 1. Research contribution

Startup outcome prediction combines incomplete data, temporal information constraints, class imbalance, and the need for evidence-supported explanations. The proposed framework investigates whether stigmergic Ant Colony Optimization (ACO) can improve historical context selection for retrieval-augmented inference by jointly optimizing relevance, diversity, evidence quality, and historical outcome contrast.

The closely related baseline literature includes Gao and Xiao (2024), which investigates GraphRAG-augmented multivariate time-series startup success prediction (citation key `gaoxiao2024` in the accompanying manuscript). The research compares conventional classifiers, similarity retrieval, alternative optimization strategies, revised ACO configurations, and LLM methods. It does not claim universal superiority of ACO.

### Empirical research results (original data, not the public demo)

| Measurement | Reported result |
|---|---:|
| Original Crunchbase company records | 196,553 |
| Temporally eligible resolved-outcome cohort | 1,654 |
| Expanded historical reference population | 630 |
| Historical success / failure | 474 / 156 |
| Primary predictive features | 8 |
| Final paired evaluation | 58 companies |
| Compared methods | 19 |
| Final LLM predictions | 522 (9 methods × 58 companies) |
| Expanded weighted LR macro-F1 | 0.6037 |
| Revised ACO macro-F1 | 0.4987 |
| Initial ACO / similarity mean context fitness | 0.7364 / 0.6143 |
| Exploratory semantic assessment | 2,928 claims across 180 responses |
| Pooled grounding | 85.65% |

Improved context fitness did not consistently improve prediction. Selected paired predictive comparisons were nonsignificant after correction. Automated grounding is exploratory and is not independently human-validated. Refer to the manuscript for the evaluation protocol, confidence intervals, outcome conditioning and limitations.

## 2. Dataset, feature dictionary and reproducibility

Original research uses a 2013 Crunchbase relational snapshot, with company, funding round, investment, milestone, relationship, acquisition and IPO records. The prediction date is 12 calendar months after first valid dated funding; the outcome horizon is the following 36 months. Acquisition/IPO and closure are operational outcome labels; unresolved and operating companies are excluded. The model is not a calibrated probability of unconditional business success.

| Predictive feature | Definition |
|---|---|
| Total funding | Recorded funding in USD |
| Funding rounds | Number of recorded rounds |
| Company age | Years as of the prediction date |
| Funding velocity | Funding per year of valid age |
| Milestones | Recorded milestone count |
| Milestone velocity | Recorded milestones per year |
| Relationships | Recorded relationship count |
| Relationship density | Distinct recorded associated people per year |

Funding amount coverage and valid-age indicators contribute to evidence quality, rather than being extra predictive dimensions. Missing values and scaling use parameters fitted on historical training data; see the manuscript and Python source.

- `dataset/`: dataset documentation and deployment-bundle preparation.
- `prepare_inference_artifacts.py`: prepares the research inference artifacts.
- `tests/integration/create_fixtures.py`: deterministic synthetic data and result fixtures for software testing, not new research evidence.
- Authorized original data, processed records, private response caches and trained deployment files are intentionally not redistributed in this repository. Obtain the original dataset through its permitted source and follow the research pipeline below. Review data redistribution terms before committing any actual records. The synthetic fixtures are a reproducible demonstration substitute, not a licensed sample of original observations.

The private deployment bundle contains seven inference files and eleven Research Explorer result files. The original historical matrix and public synthetic matrix both have dimensions 630 × 8, but contain different records.

## 3. Multi-technology application architecture

```mermaid
flowchart TD
    B[Browser] -->|HTTPS 443| N[Nginx on AWS EC2]
    N -->|Loopback 8083| F[Public Next.js frontend]
    F -->|REST HTTP| P[PHP Apache backend]
    P -->|Internal HTTP 5000| R[Python Flask / Gunicorn]
    P --> DB[(Public SQLite volume)]
    R --> S[Synthetic inference artifacts and results]
    R --> C[(Public prediction cache)]
    A[Authorized SSH tunnel] -->|Loopback 8082| PF[Private Next.js frontend]
    PF --> PP[Private PHP backend]
    PP --> PR[Private Python research engine]
    PP --> PDB[(Private SQLite volume)]
    PR --> D[Authorized original research artifacts]
    PR --> PC[(Private prediction cache)]
```

The Next.js frontend uses a same-origin server-side API gateway to the PHP business layer. PHP manages registration/login, authenticated requests, validation orchestration, prediction history and SQLite persistence. Flask serves prediction and research endpoints; the engine performs feature engineering, weighted Logistic Regression, historical retrieval and revised ACO optimization. Optional Gemini-assisted inference is disabled by default. The PHP and Python ports are internal to separate Docker networks.

### Repository layout

```text
backend/                         Python research API and Dockerfiles
backend-php/                     PHP API, Composer, PHPUnit and PHPStan
frontend-next/                   Next.js application and unit tests
frontend/                        Legacy research explorer (preserved)
src/stigmergic_xrag/              Research pipeline and live prediction engine
dataset/                         Dataset and deployment documentation
configs/                         Research settings and prompts
tests/integration/               Synthetic fixtures, E2E and persistence tests
.github/workflows/               Independent CI and combined quality gate
ansible/                         Container inventory and monitoring playbook
paper/                           Manuscript LaTeX, bibliography and compiled PDF
compose.yaml                     Legacy local explorer Compose configuration
compose.integration.yaml         Multi-tier integration environment
compose.production.yaml          Three-tier production orchestration
compose.production-ci.yaml       Synthetic production test override
.env.example                     Documented configuration without credentials
docs/                            Research traceability and capstone evidence
```

## 4. Run the complete stack using Docker Compose

Requirements: Git, Docker Engine / Docker Desktop, Docker Compose plugin. Use the production or integration Compose files explicitly; the older root Compose configuration is retained for the earlier research explorer.

### Reproduce the production application with synthetic fixtures (no API key)

From the repository root on Linux/WSL or GitHub Actions:

```bash
docker compose --env-file .env.example -p xrag-production-ci \
  -f compose.production.yaml -f compose.production-ci.yaml build

docker run --rm --network none --user "$(id -u):$(id -g)" --env HOME=/tmp \
  --mount "type=bind,source=$(pwd),target=/workspace" \
  --workdir /workspace stigmergic-xrag-research:v1.0.0 \
  python -u tests/integration/create_fixtures.py

docker compose --env-file .env.example -p xrag-production-ci \
  -f compose.production.yaml -f compose.production-ci.yaml \
  up -d --no-build --wait --wait-timeout 180
```

Open http://127.0.0.1:13000 and execute:

```bash
XRAG_E2E_URL=http://127.0.0.1:13000 python3 -u tests/integration/test_e2e.py
```

These commands use disposable synthetic test data. When done, remove the test stack only:

```bash
docker compose --env-file .env.example -p xrag-production-ci \
  -f compose.production.yaml -f compose.production-ci.yaml down -v
```

### Authorized original research deployment

Prepare the bundle with the project's dataset preparation script (see `dataset/`), set up the private environment, and mount the required inference/result directories:

```bash
cp .env.example .env
chmod 600 .env
docker compose -f compose.production.yaml config --quiet
docker compose -f compose.production.yaml up -d --build --wait --wait-timeout 240
docker compose -f compose.production.yaml ps
```

Default private frontend: http://127.0.0.1:8082. Configure `XRAG_DEPLOY_INFERENCE_DIR` and `XRAG_DEPLOY_RESULTS_DIR` to point to the authorized bundle. Do not commit the actual `.env` file, credentials or private artifacts.

### Application usage

Register a demonstration user, log in, preview engineered features, submit a startup prediction, examine retrieved historical evidence and ACO optimization, browse prediction history and the Research Explorer. The local offline model does not require any Gemini API calls.

## 5. Independent CI and combined quality gate

| Workflow | Verification |
|---|---|
| `backend-ci.yml` | PHP Composer, syntax, PHPUnit, PHPStan and research-engine checks |
| `frontend-ci.yml` | npm install, ESLint, unit tests and production build |
| `integration-e2e.yml` | Independent backend/frontend gates, Docker E2E tests, production E2E tests, persistence verification, final quality gate |

The observed full-stack test suite passed 17 tests with synthetic fixtures; production persistence verification and the earlier independent CI workflows also passed. The combined quality gate depends on successful completion of all four upstream jobs.

The final quality-gate job produces a commit-specific source deployment archive and SHA-256 checksum on successful push or manual workflow runs. Failed prerequisite checks prevent publication of this deployment artifact. Use the artifact from the successful workflow run of the exact commit being deployed, rather than an untested working-tree export. Download the archive from the workflow run's Artifacts section, verify its checksum, and securely transfer and deploy it on EC2. Initial EC2 deployment was manual; this gated release mechanism does not automatically connect to or deploy onto EC2.

Workflow results: [Backend CI](https://github.com/FatimaShahid-26/Stigmergic-XRAG/actions/workflows/backend-ci.yml) · [Frontend CI](https://github.com/FatimaShahid-26/Stigmergic-XRAG/actions/workflows/frontend-ci.yml) · [Full-stack CI](https://github.com/FatimaShahid-26/Stigmergic-XRAG/actions/workflows/integration-e2e.yml).

## 6. AWS deployment and security

| Property | Configuration |
|---|---|
| Instance type | m7i-flex.large, x86_64 |
| OS | Ubuntu 26.04.1 LTS |
| CPU / memory | 2 vCPU / approximately 8 GiB |
| Root filesystem | Approximately 28 GiB usable |
| Docker Engine / Compose | 29.10.2 / 5.8.1 |
| Private frontend | 127.0.0.1:8082 (SSH tunnel) |
| Public demo frontend | 127.0.0.1:8083 (Nginx HTTPS proxy) |
| Public URL | https://32.236.227.112/ (synthetic demonstration) |
| Security group | SSH 22 restricted to authorized source IP; HTTP 80 and HTTPS 443 for public web access |
| HTTPS | Let's Encrypt IP-address certificate, short-lived, managed by Certbot with Nginx reload hook |

To run the isolated public project, create a separate private configuration file on EC2 with:

```dotenv
GEMINI_API_KEY=
XRAG_DEPLOY_HOST=127.0.0.1
XRAG_DEPLOY_PORT=8083
XRAG_DEPLOY_RESULTS_DIR=./dataset/public-demo/results
XRAG_DEPLOY_INFERENCE_DIR=./dataset/public-demo/inference
XRAG_ALLOW_LIVE_LLM=false
```

Save it as `.env.public` with owner-only permissions; populate those directories exclusively with generated synthetic fixtures. Start the project using the same production configuration without sharing private volumes:

```bash
docker compose --env-file .env.public -p xrag-public \
  -f compose.production.yaml up -d --no-build --wait --wait-timeout 240
```

The Nginx reverse proxy routes HTTPS only to public port 8083. HTTP redirects to HTTPS except for the certificate challenge endpoint. Internal application ports are not exposed by the security group. Verify the synthetic data bind mounts and the independent named database/cache volumes before opening access. Keep the short-lived certificate renewed and update the configuration if the instance's public IP changes.

Health verification:

```bash
curl -fsS https://32.236.227.112/api/health
curl -fsS https://32.236.227.112/api/prediction-health
```

Authorized private browser access uses SSH local port forwarding:

```bash
ssh -i /path/to/your-key.pem -N -L 18082:127.0.0.1:8082 ubuntu@32.236.227.112
```

Open http://localhost:18082. Never publish the key, original dataset or real authentication credentials.

### Measured deployment resources

| Service | Individual image disk usage | Sequential build time | Private stack memory snapshot |
|---|---:|---:|---:|
| Next.js | 415 MB | 33.3 s | 37.37 MiB |
| PHP | 781 MB | 26.0 s | 15.44 MiB |
| Python | 734 MB | 43.1 s | 144.50 MiB |
| Total | 1930 MB | 102.4 s | 197.31 MiB |

Docker reported 1.813 GB of image storage (shared-layer/storage accounting). A later snapshot of all six private/public containers reported 418.49 MiB total memory. These are observed deployment snapshots, not load-testing or scalability benchmarks.

## 7. Ansible configuration

The container inventory names the running services. The monitoring playbook installs missing `procps` and `iproute2` packages and verifies `ps` and `ss` versions using the Docker connection plugin. Run on the EC2 control node where Docker and Ansible are installed:

```bash
cd ansible
sudo ansible-galaxy collection list community.docker
sudo ansible-playbook -i inventory.ini install_monitoring.yml --syntax-check
sudo ansible-playbook -i inventory.ini install_monitoring.yml
sudo ansible-playbook -i inventory.ini install_monitoring.yml
```

Original recorded first run: all three private containers reported one change and no failures. Second run: zero changes and no failures, confirming idempotency. If the expanded inventory targets the public demonstration containers, record its verification output separately. Packages installed into running containers need reapplication after recreation. These are diagnostic utilities, not a continuous alerting platform.

## 8. Manuscript and assessment evidence

See [paper/](paper/) for the complete Overleaf LaTeX project, bibliography and compiled manuscript PDF. The paper evaluates the original scientific dataset, while the public demonstration uses synthetic fixtures. It documents the architecture, CI, Docker, AWS resource measurements, Ansible and reproducibility limitations. Confirm the specific target journal's required template before claiming journal-format compliance; IEEE conference format is not automatically a journal template.

Recommended submission evidence directory: `docs/capstone/evidence/`. Include actual screenshots or sanitized terminal output for:

- Independent backend, frontend and combined integration workflows passing, including the final quality gate and release artifact.
- Production Docker image sizes, Compose status, network and volumes.
- EC2 instance and security group inbound rules.
- Public HTTPS browser and successful synthetic prediction; label as synthetic.
- Ansible first and second runs and post-configuration health checks.
- Final repository tree and compiled manuscript.

Do not publish PEM keys, real API keys, authorization tokens, private historical records, user credentials or sensitive account information in screenshots or logs.

## 9. Original frozen research reproduction instructions

The following section retains the original notebook refactor and offline-reproduction guidance. This describes the frozen research pipeline, rather than the later web application deployment.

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