# Image for both classifier-bootstrap (downloads models) and classifier
# (serves them) — docker-compose.yml gives each a different `command:`,
# so there's one image to build, not two.
FROM python:3.12-slim

WORKDIR /app

# CPU-only torch wheel first, from PyTorch's own CPU index — avoids pulling
# the multi-GB CUDA build that PyPI's default index would otherwise select.
# No GPU by default here, same as the `ollama` service (see the README's
# "Scaling to production" section for the GPU path).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py schemas.py bootstrap.py optimize.py ./
