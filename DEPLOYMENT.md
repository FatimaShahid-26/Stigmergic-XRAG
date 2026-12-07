# Stigmergic-XRAG local research explorer

This add-on does not modify the research pipeline. It exposes existing saved experimental outputs, including predictions and historical evidence, through a read-only Flask REST API. It is not live prediction on new companies. All data stays local unless you explicitly publish it.

Extract into the directory containing the existing `main.py`. Do not overwrite unrelated files. In PowerShell, from the project root:

```powershell
python -m pip install -r backend/requirements.txt
$env:XRAG_RESULTS_DIR = (Resolve-Path '../../Stigmergic-XRAG_Reproduction/results').Path
python backend/app.py
```

Open http://127.0.0.1:5000/ and http://127.0.0.1:5000/api/health. The local Flask server serves both frontend and API on the same origin. Stop with Ctrl+C. Run smoke tests from `backend` using `python -m unittest -v test_app` (synthetic fixtures, no API calls).

For Docker, start Docker Desktop and run `docker compose config`, `docker compose up --build -d`, `docker compose ps`. Open http://localhost:8080 and test the saved prediction explorer. The frontend Nginx container proxies `/api/` to Flask on the Compose network. The actual research artifacts are mounted read-only from the sibling reproduction directory, never copied into the image. If the path differs, set `$env:XRAG_HOST_RESULTS_DIR` to the absolute results directory. Stop using `docker compose down`.

The GitHub workflow builds both images and runs backend smoke tests with synthetic fixtures. It does not deploy, publish images, verify scientific results, or run live LLM inference. Before committing, review `git status --short`, the staged diff and data usage permissions. Keep raw data, caches, private review records, credentials, and unpublished sensitive materials out of Git. Use a private repository if appropriate. Do not report a successful run until verified locally and in GitHub Actions.
