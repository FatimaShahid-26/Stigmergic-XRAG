# Local live prediction deployment

Run from the project root. Start Docker Desktop and stop the standalone Flask process before starting Compose. Preserve your existing `.env`. Set `XRAG_HOST_RESULTS_DIR` to the existing reproduced results directory and ensure `artifacts/inference` and `artifacts/prediction_cache` exist. Generate inference artifacts using `prepare_inference_artifacts.py` only if missing. Run `docker compose config --quiet`, `docker compose up --build -d`, and `docker compose ps`. Open http://127.0.0.1:8080/predict.html. The original explorer remains at http://127.0.0.1:8080/.

The backend uses a root build context and `backend/Dockerfile.dockerignore` allowlist; the old backend/.dockerignore is no longer active for this build. Research results and inference artifacts are read-only host mounts. The live cache is a writable host mount shared with CLI. Credentials are runtime environment variables only; do not share unredacted Compose configuration or container inspection output. Both ports are loopback-only. This is a local research demonstration, not a hardened public service.

CI builds images and runs 34 tests without real datasets or network access for the Python tests. Run the 15 artifact-dependent retrieval tests locally in the backend container using `docker compose exec backend python /app/tests/test_live_retrieval.py`. The CI frontend check verifies asset presence, not browser behavior. Actual Gemini calls require explicit opt-in; cache hits do not consume quota. The model may produce unsupported statements even with valid evidence IDs.

Stop with `docker compose down`; host artifacts and cache remain. Do not delete the host cache unless intentionally discarding saved responses.
