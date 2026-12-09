FROM python:3.12-slim
WORKDIR /app
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt
COPY backend/app.py backend/prediction_api.py backend/test_app.py backend/test_prediction_api.py /app/backend/
COPY src/stigmergic_xrag/__init__.py /app/src/stigmergic_xrag/__init__.py
COPY src/stigmergic_xrag/prediction/ /app/src/stigmergic_xrag/prediction/
COPY configs/system_prompt.txt /app/configs/system_prompt.txt
COPY tests/test_startup_features.py tests/test_live_llm.py tests/test_live_retrieval.py /app/tests/
COPY frontend/index.html frontend/predict.html frontend/style.css frontend/app.js frontend/predict.css frontend/predict.js /app/frontend/
ENV XRAG_BIND_HOST=0.0.0.0 XRAG_RESULTS_DIR=/research/results PYTHONUNBUFFERED=1 XRAG_INFERENCE_DIR=/app/artifacts/inference XRAG_PREDICTION_CACHE_DIR=/app/artifacts/prediction_cache XRAG_PROMPT_PATH=/app/configs/system_prompt.txt
WORKDIR /app/backend
EXPOSE 5000
CMD ["python", "app.py"]
