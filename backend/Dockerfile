FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py test_app.py ./
ENV XRAG_BIND_HOST=0.0.0.0 XRAG_RESULTS_DIR=/research/results PYTHONUNBUFFERED=1
EXPOSE 5000
CMD ["python", "app.py"]
