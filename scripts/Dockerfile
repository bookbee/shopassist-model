# Tiny image for the one-shot model-bootstrap job in docker-compose.yml —
# not the model runtime itself (that's the official ollama/ollama image),
# just the Python script that tells it which models to pull.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bootstrap.py healthcheck.py optimize_model.py ./

CMD ["python", "bootstrap.py"]
